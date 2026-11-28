"""Score every policy, sensor-noise, and particle-count pair on the same trips.

Ground truth and odometry are scored once at each noise level. They have no
particle count. The filter is scored at every particle count at that noise.
Sensor noise is the laser measurement noise. Motion noise stays at 0.05.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nav.confirm import PARTICLE_COUNTS
from nav.env import NavEnv
from nav.evaluate import run_trials, summarize
from nav.particles import ParticleFilter, ParticleFilterSource
from nav.pose import GroundTruthSource, OdometrySource
from nav.scene3d import experiment_room
from nav.trials import load_trials

POLICIES = (
    ("laser1m", 1.0, "ppo_3d_laser1m_best.zip"),
    ("laser2m", 2.0, "ppo_3d_laser2m_best.zip"),
    ("laser3m", 3.0, "ppo_3d_laser3m_best.zip"),
)
NOISE_LEVELS = (0.02, 0.05, 0.10)
LIKELIHOOD = "sum"
EXAM = "data/trials_confirm.json"


def main() -> None:
    trials = load_trials(ROOT / EXAM)["test"]
    rows: list[dict] = []
    for tag, policy_range, filename in POLICIES:
        print(f"{tag}: loading {filename}", flush=True)
        model = PPO.load(ROOT / "models" / filename, device="cpu")
        env = NavEnv(scene=experiment_room(), sensor_sigma=NOISE_LEVELS[0], policy_range=policy_range)
        for noise in NOISE_LEVELS:
            env.sensor_sigma = float(noise)
            _score_row(rows, model, env, trials, tag, policy_range, noise, "ground_truth", None, lambda _trial: GroundTruthSource())
            _score_row(
                rows,
                model,
                env,
                trials,
                tag,
                policy_range,
                noise,
                "odometry",
                None,
                lambda trial: OdometrySource(trial.odom_seed, sigma_v=0.05, sigma_omega=0.05),
            )
            for count in PARTICLE_COUNTS:
                _score_row(
                    rows,
                    model,
                    env,
                    trials,
                    tag,
                    policy_range,
                    noise,
                    "particles",
                    int(count),
                    _filter_source(env, int(count)),
                )
    _write(rows)
    print(f"wrote {ROOT / 'outputs' / 'metric_grid.json'}", flush=True)


def _filter_source(env: NavEnv, count: int):
    def source_for(trial):
        particle_filter = ParticleFilter(
            env.sensor,
            n_particles=count,
            seed=int(trial.sensor_seed),
            likelihood=LIKELIHOOD,
        )
        return ParticleFilterSource(particle_filter)

    return source_for


def _score_row(rows, model, env, trials, tag, policy_range, noise, pose, count, source_for) -> None:
    label = pose if count is None else f"{pose}_{count}"
    print(f"{tag} noise={noise:.2f} {label}: {len(trials)} trips", flush=True)
    summary = summarize(run_trials(model, trials, source_for, sensor_sigma=noise, env=env))
    row = {
        "policy": tag,
        "policy_range_m": policy_range,
        "sensor_noise_m": noise,
        "pose": pose,
        "n_particles": count,
        **summary,
    }
    rows.append(row)
    print(
        f"  success={summary['successes']}/{summary['n']} "
        f"rmse={summary['position_rmse']:.3f} "
        f"clearance={summary['min_clearance']:.3f} "
        f"time={summary['median_success_time_s']} "
        f"update_ms={summary['mean_update_ms']:.2f}",
        flush=True,
    )
    _write(rows)


def _write(rows: list[dict]) -> None:
    path = ROOT / "outputs" / "metric_grid.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "exam": EXAM,
        "n_trips": rows[0]["n"] if rows else None,
        "sensor_noise_m": list(NOISE_LEVELS),
        "particle_counts": list(PARTICLE_COUNTS),
        "likelihood": LIKELIHOOD,
        "motion_noise": 0.05,
        "rows": rows,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (ROOT / "outputs" / "metric_grid.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: dict) -> str:
    lines = [
        "# Localization grid",
        "",
        "Same 30 trips for every cell (`data/trials_confirm.json`).",
        "Each policy is frozen. A cell changes only the pose source, the particle count, or the laser noise.",
        "",
        "Sensor noise levels are 0.02 m, 0.05 m, and 0.10 m.",
        "0.05 m is the noise used while these policies were trained.",
        "The original plan named a noise sweep and did not list the levels, so these three were used.",
        "Motion noise on odometry and on the filter stays at 0.05.",
        "The filter scores beams with the sum likelihood.",
        "",
        "## Metric key",
        "",
        "| Metric | How it is combined | Which way is better |",
        "| --- | --- | --- |",
        "| Success rate | Trips that reached the goal, divided by 30 | Higher |",
        "| Localization error | Root-mean-square position miss along each trip, then the average of those trip scores, in meters. A large miss counts more than a small one | Lower |",
        "| Obstacle clearance | Closest the body came to an obstacle on that trip, then the average of those closest approaches, in meters | Higher, because farther from obstacles is better |",
        "| Travel time | Median duration of the trips that reached the goal, in seconds. Crashes and timeouts are left out. A step is 0.1 s | Lower |",
        "| Filter update time | Average time of one pose update, in milliseconds. For the particle rows this is the filter. For ground truth and odometry it is that pose source, which does much less work | Lower |",
        "",
    ]
    by_policy: dict[str, list[dict]] = {}
    for row in payload["rows"]:
        by_policy.setdefault(row["policy"], []).append(row)
    for tag, _policy_range, _filename in POLICIES:
        group = by_policy.get(tag, [])
        if not group:
            continue
        lines.append(f"## {tag}")
        lines.append("")
        lines.append(
            "| Laser noise | Pose | Particles | Success rate | Localization error | Obstacle clearance | Travel time | Update time |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in group:
            particles = "—" if row["n_particles"] is None else str(row["n_particles"])
            travel = "—" if row["median_success_time_s"] is None else f"{row['median_success_time_s']:.1f} s"
            lines.append(
                "| {noise:.2f} m | {pose} | {particles} | {successes}/{n} ({rate:.0%}) | {rmse:.3f} m | {clear:.3f} m | {travel} | {update:.2f} ms |".format(
                    noise=row["sensor_noise_m"],
                    pose=row["pose"].replace("_", " "),
                    particles=particles,
                    successes=row["successes"],
                    n=row["n"],
                    rate=row["success_rate"],
                    rmse=row["position_rmse"],
                    clear=row["min_clearance"],
                    travel=travel,
                    update=row["mean_update_ms"],
                )
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
