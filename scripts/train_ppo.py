"""Train PPO policies that see the goal arrow plus a short laser.

The sensor still measures 6 m, and that full scan is what a pose source
receives. The policy's copy is clipped to 1 m, 2 m, or 3 m. Each range keeps
its own checkpoint. The 6 m policy in ppo_3d_bearing_best.zip is left alone.

The 30 test trips are scored only after a seed reaches 80% on the 20 validation
trips. A second seed is trained only when the first misses that bar. The latest
weights cannot replace the best checkpoint.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nav.env import NavEnv
from nav.evaluate import run_trials, summarize
from nav.gates import run_gates
from nav.pose import GroundTruthSource
from nav.scene3d import experiment_room
from nav.trials import load_or_create_trials

ACTOR_ARCH = [64, 64]
VALIDATION_GATE = 0.8
POLICY_RANGES = (1.0, 2.0, 3.0)


def main() -> None:
    args = _parse_args()
    models_dir = ROOT / "models"
    outputs_dir = ROOT / "outputs"
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    trials = load_or_create_trials(ROOT / "data" / "trials.json")
    forbidden = tuple(
        trial.forbidden_key() for trial in trials["validation"] + trials["test"]
    )

    reports = []
    for policy_range in args.ranges:
        report = _run_range(
            args, policy_range, trials, forbidden, models_dir, outputs_dir
        )
        reports.append(report)
        chosen = _choose(reports)
        _write(
            outputs_dir / "gates_3d_ranges.json",
            {"ranges": reports, "chosen_tag": None if chosen is None else chosen["tag"]},
        )

    chosen = _choose(reports)
    if chosen is None:
        print("no laser range passed the three gates", flush=True)
        for report in reports:
            _print_range(report)
        return

    frozen = models_dir / "ppo_3d_short_best.zip"
    shutil.copyfile(chosen["frozen"], frozen)
    print(f"chosen={chosen['tag']} frozen={frozen}", flush=True)


def _run_range(
    args: argparse.Namespace,
    policy_range: float,
    trials: dict,
    forbidden: tuple,
    models_dir: Path,
    outputs_dir: Path,
) -> dict:
    tag = _tag(policy_range)
    print(f"{tag}: policy laser {policy_range:.1f} m", flush=True)
    first = _train_seed(
        args, 0, policy_range, tag, trials["validation"], forbidden, models_dir, outputs_dir
    )
    chosen = first if first["best_success"] >= VALIDATION_GATE else None
    second = None
    if chosen is None and not args.one_seed:
        print(f"{tag}: validation stayed under 80%; training seed 1", flush=True)
        second = _train_seed(
            args, 1, policy_range, tag, trials["validation"], forbidden, models_dir, outputs_dir
        )
        if second["best_success"] >= VALIDATION_GATE:
            chosen = second

    report = {
        "tag": tag,
        "policy_range": policy_range,
        "seed0": first,
        "seed1": second,
        "validated_seed": None if chosen is None else chosen["seed"],
    }
    if chosen is None:
        report["test_scored"] = False
        report["ready_for_particle_filter"] = False
        _write(outputs_dir / f"gates_3d_{tag}.json", report)
        print(f"{tag}: validation gate not met; test trips were not scored", flush=True)
        return report

    frozen = models_dir / f"ppo_3d_{tag}_best.zip"
    shutil.copyfile(chosen["best_path"], frozen)
    report["frozen"] = str(frozen)
    report["validated_seed"] = chosen["seed"]
    report["test_scored"] = True
    if args.gates:
        model = PPO.load(frozen, device="cpu")
        gates = run_gates(model, trials["test"], env=_make_env(policy_range=policy_range))
        report.update(gates)
        _write(outputs_dir / f"gates_3d_{tag}.json", report)
        print(f"{tag}:", flush=True)
        _print_gates(report)
    print(f"{tag}: frozen={frozen}", flush=True)
    return report


def _train_seed(
    args: argparse.Namespace,
    seed: int,
    policy_range: float,
    tag: str,
    validation: list,
    forbidden: tuple,
    models_dir: Path,
    outputs_dir: Path,
) -> dict:
    env = Monitor(_make_env(forbidden, policy_range))
    model = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        device="cpu",
        learning_rate=3e-4,
        n_steps=min(2048, args.timesteps),
        batch_size=min(64, args.timesteps),
        gamma=0.99,
        ent_coef=0.01,
        policy_kwargs={"net_arch": dict(pi=list(ACTOR_ARCH), vf=list(ACTOR_ARCH)), "activation_fn": torch.nn.ReLU},
        verbose=0,
    )
    best_success = -1.0
    best_dist = float("inf")
    history: list[dict] = []
    best_path = models_dir / f"ppo_3d_{tag}_best_seed{seed}.zip"
    last_path = models_dir / f"ppo_3d_{tag}_last_seed{seed}.zip"
    trained = 0
    while trained < args.timesteps:
        chunk = min(args.chunk, args.timesteps - trained)
        print(f"{tag} seed {seed}: training {chunk} steps", flush=True)
        model.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
        trained += chunk
        model.save(last_path.with_suffix(""))
        score = _validate(model, validation, policy_range)
        row = {"timesteps": int(model.num_timesteps), **score}
        history.append(row)
        print(
            f"{tag} seed {seed} steps={row['timesteps']} "
            f"success={row['success_rate']:.2f} dist={row['mean_final_dist']:.2f}",
            flush=True,
        )
        if _better(row["success_rate"], row["mean_final_dist"], best_success, best_dist):
            best_success = float(row["success_rate"])
            best_dist = float(row["mean_final_dist"])
            model.save(best_path.with_suffix(""))
            print(f"{tag} seed {seed}: new best checkpoint", flush=True)
        _write(
            outputs_dir / f"ppo_3d_{tag}_seed{seed}.json",
            {
                "seed": seed,
                "policy_range": policy_range,
                "best_success": best_success,
                "best_dist": best_dist,
                "history": history,
            },
        )
        _plot(history, outputs_dir / f"ppo_3d_{tag}_seed{seed}.png", tag, seed)
    return {
        "seed": seed,
        "policy_range": policy_range,
        "best_success": best_success,
        "best_dist": best_dist,
        "best_path": str(best_path),
        "history": history,
    }


def _make_env(forbidden: tuple = (), policy_range: float = 2.0) -> NavEnv:
    """The 3D room. The policy laser is clipped. The pose source still gets 6 m."""
    return NavEnv(
        scene=experiment_room(),
        forbidden=forbidden,
        sensor_sigma=0.05,
        policy_range=policy_range,
    )


def _validate(model, validation: list, policy_range: float) -> dict[str, float]:
    records = run_trials(
        model,
        validation,
        lambda _trial: GroundTruthSource(),
        env=_make_env(policy_range=policy_range),
    )
    summary = summarize(records)
    return {
        "success_rate": float(summary["success_rate"]),
        "mean_final_dist": float(summary["mean_final_dist"]),
        "position_rmse": float(summary["position_rmse"]),
        "collision_rate": float(summary["collision_rate"]),
    }


def _choose(reports: list[dict]) -> dict | None:
    """Prefer the range whose wrong pose hurts the most, once every gate passes."""
    ready = [report for report in reports if report.get("ready_for_particle_filter")]
    if not ready:
        return None
    return max(
        ready,
        key=lambda report: (
            float(report["pose_drop"]),
            float(report["ground_truth"]["success_rate"]),
        ),
    )


def _better(success: float, dist: float, best_success: float, best_dist: float) -> bool:
    if success > best_success + 1e-9:
        return True
    return abs(success - best_success) <= 1e-9 and dist < best_dist - 1e-9


def _plot(history: list[dict], path: Path, tag: str, seed: int) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(
        [row["timesteps"] for row in history],
        [row["success_rate"] for row in history],
        color="#1d4e89",
        marker="o",
    )
    ax.axhline(VALIDATION_GATE, color="#2b8a3e", linewidth=1, label="80% validation gate")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("validation success")
    ax.set_title(f"PPO {tag} seed {seed}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _print_gates(report: dict) -> None:
    ground = report["ground_truth"]
    print(
        f"test success={ground['success_rate']:.2f} "
        f"wilson=({ground['wilson_low']:.2f}, {ground['wilson_high']:.2f})",
        flush=True,
    )
    print(f"pose drop={report['pose_drop']:.2f}", flush=True)
    baseline = report["odometry_doubled"] if report["odometry_baseline"] == "doubled" else report["odometry"]
    print(
        f"odometry={baseline['success_rate']:.2f} baseline={report['odometry_baseline']}",
        flush=True,
    )
    print(f"ready_for_particle_filter={report['ready_for_particle_filter']}", flush=True)


def _print_range(report: dict) -> None:
    success = report["seed0"]["best_success"]
    if report.get("seed1") is not None:
        success = max(success, report["seed1"]["best_success"])
    print(
        f"{report['tag']}: validation={success:.2f} "
        f"ready={report.get('ready_for_particle_filter', False)}",
        flush=True,
    )


def _tag(policy_range: float) -> str:
    return f"laser{policy_range:g}m"


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the frozen PPO navigation policy.")
    parser.add_argument("--timesteps", type=int, default=400_000)
    parser.add_argument("--chunk", type=int, default=20_000)
    parser.add_argument("--ranges", type=float, nargs="+", default=list(POLICY_RANGES))
    parser.add_argument("--one-seed", action="store_true")
    parser.add_argument("--no-gates", action="store_true")
    args = parser.parse_args()
    args.gates = not args.no_gates
    return args


if __name__ == "__main__":
    main()
