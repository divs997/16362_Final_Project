"""Score the chosen 3 m driver while swapping only the pose source.

The exam list is data/trials_confirm.json. The driver is
models/ppo_3d_laser3m_best.zip. The filter uses the locked sum likelihood.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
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

POLICY_RANGE = 3.0
MODEL = "ppo_3d_laser3m_best.zip"


class _CountedFilter(ParticleFilterSource):
    def __init__(self, particle_filter: ParticleFilter) -> None:
        super().__init__(particle_filter)
        self.neffs: list[float] = []

    def step(self, action: np.ndarray, ranges: np.ndarray, dt: float):
        estimate = super().step(action, ranges, dt)
        self.neffs.append(float(self.filter.n_eff))
        return estimate


def main() -> None:
    trials = load_trials(ROOT / "data" / "trials_confirm.json")["test"]
    model = PPO.load(ROOT / "models" / MODEL, device="cpu")
    conditions = [
        ("ground_truth", lambda trial: GroundTruthSource()),
        (
            "odometry",
            lambda trial: OdometrySource(trial.odom_seed, sigma_v=0.05, sigma_omega=0.05),
        ),
    ]
    for count in PARTICLE_COUNTS:
        conditions.append((f"particles_{count}", _filter_source(count)))

    reports = []
    for name, source_for in conditions:
        print(f"{name}: scoring {len(trials)} trips", flush=True)
        summary = _score(model, trials, source_for)
        reports.append({"condition": name, **summary})
        print(
            f"{name}: success={summary['successes']}/{summary['n']} "
            f"rmse={summary['position_rmse']:.3f} update_ms={summary['mean_update_ms']:.2f}",
            flush=True,
        )
        _write(reports)
    print("wrote outputs/particle_sweep.json", flush=True)


def _filter_source(count: int):
    def source_for(trial):
        env_sensor = RangeSensorHolder.sensor
        particle_filter = ParticleFilter(
            env_sensor,
            n_particles=count,
            seed=int(trial.sensor_seed),
            likelihood="sum",
        )
        return _CountedFilter(particle_filter)

    return source_for


def _score(model, trials, source_for) -> dict:
    counted: list[_CountedFilter] = []

    def wrapped(trial):
        source = source_for(trial)
        if isinstance(source, _CountedFilter):
            counted.append(source)
        return source

    records = run_trials(model, trials, wrapped, env=_env())
    summary = summarize(records)
    if counted:
        means = [float(np.mean(source.neffs)) for source in counted if source.neffs]
        summary["mean_neff"] = float(np.mean(means)) if means else None
    return summary


def _env() -> NavEnv:
    env = NavEnv(scene=experiment_room(), sensor_sigma=0.05, policy_range=POLICY_RANGE)
    RangeSensorHolder.sensor = env.sensor
    return env


class RangeSensorHolder:
    sensor = None


def _write(reports: list[dict]) -> None:
    path = ROOT / "outputs" / "particle_sweep.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "driver": "laser3m",
        "model": MODEL,
        "exam": "data/trials_confirm.json",
        "likelihood": "sum",
        "policy_range_m": POLICY_RANGE,
        "conditions": reports,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
