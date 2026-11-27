"""Score the short-laser drivers on a new exam with one stuck pose error.

Earlier gate files are left untouched. This script writes
outputs/persistent_bias.json and does not start a particle-count sweep.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nav.confirm import (
    BIAS_SIGMA_XY,
    BIAS_SIGMA_YAW,
    CONFIRM_NEAR_M,
    CONFIRM_SEED,
    choose_driver,
)
from nav.env import NavEnv
from nav.evaluate import paired_bootstrap_diff, run_trials, summarize
from nav.pose import GroundTruthSource, PersistentBiasSource
from nav.scene3d import experiment_room
from nav.trials import generate_disjoint_trials, load_trials, save_trials

DRIVERS = (
    ("laser1m", 1.0, "ppo_3d_laser1m_best.zip"),
    ("laser2m", 2.0, "ppo_3d_laser2m_best.zip"),
    ("laser3m", 3.0, "ppo_3d_laser3m_best.zip"),
)
BIAS_SEED_OFFSET = 44021


def main() -> None:
    trials = _confirmatory_trials()
    reports = []
    for tag, policy_range, filename in DRIVERS:
        print(f"{tag}: scoring {len(trials)} new trips", flush=True)
        model = PPO.load(ROOT / "models" / filename, device="cpu")
        env = _env(policy_range)
        truth = run_trials(model, trials, lambda _trial: GroundTruthSource(), env=env)
        biased = run_trials(
            model,
            trials,
            lambda trial: PersistentBiasSource(
                BIAS_SIGMA_XY,
                BIAS_SIGMA_YAW,
                seed=trial.sensor_seed + BIAS_SEED_OFFSET,
            ),
            env=_env(policy_range),
        )
        gap = paired_bootstrap_diff(
            [record.success for record in truth],
            [record.success for record in biased],
        )
        truth_summary = summarize(truth)
        bias_summary = summarize(biased)
        report = {
            "tag": tag,
            "policy_range": policy_range,
            "ground_truth": truth_summary,
            "persistent_bias": bias_summary,
            "bias_gap": gap,
        }
        reports.append(report)
        print(
            f"{tag}: truth={truth_summary['successes']}/{truth_summary['n']} "
            f"stuck={bias_summary['successes']}/{bias_summary['n']} "
            f"gap={gap['diff']:.2f} interval=({gap['low']:.2f}, {gap['high']:.2f})",
            flush=True,
        )
        _write({"protocol": _protocol(), "reports": reports, "chosen_tag": None})

    chosen = choose_driver(reports)
    payload = {
        "protocol": _protocol(),
        "reports": reports,
        "chosen_tag": None if chosen is None else chosen["tag"],
    }
    _write(payload)
    if chosen is None:
        print("no driver passed the confirmatory rule", flush=True)
        return
    print(f"chosen={chosen['tag']}", flush=True)


def _confirmatory_trials():
    path = ROOT / "data" / "trials_confirm.json"
    if path.exists():
        return load_trials(path)["test"]
    saved = load_trials(ROOT / "data" / "trials.json")
    existing = saved["validation"] + saved["test"]
    fresh = generate_disjoint_trials(
        existing, n=30, seed=CONFIRM_SEED, near_m=CONFIRM_NEAR_M
    )
    save_trials(path, {"validation": [], "test": fresh}, seed=CONFIRM_SEED)
    print(f"wrote {path}", flush=True)
    return fresh


def _env(policy_range: float) -> NavEnv:
    return NavEnv(scene=experiment_room(), sensor_sigma=0.05, policy_range=policy_range)


def _protocol() -> dict:
    return {
        "status": "confirmatory",
        "prior_gate_files": "exploratory",
        "exam": "data/trials_confirm.json",
        "exam_seed": CONFIRM_SEED,
        "near_m": CONFIRM_NEAR_M,
        "bias_sigma_xy_m": BIAS_SIGMA_XY,
        "bias_sigma_yaw_rad": BIAS_SIGMA_YAW,
        "rule": "true-pose success >= 0.8 and paired interval floor > 0",
        "selection": "highest interval floor among drivers that pass",
    }


def _write(payload: dict) -> None:
    path = ROOT / "outputs" / "persistent_bias.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
