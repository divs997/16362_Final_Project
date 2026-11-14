"""Score a frozen PPO checkpoint on the saved test trips."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO

from nav.gates import run_gates
from nav.trials import load_trials


def main() -> None:
    args = _parse_args()
    trials = load_trials(ROOT / "data" / "trials.json")
    model = PPO.load(args.model, device="cpu")
    report = run_gates(model, trials["test"])
    out = ROOT / "outputs" / "gates.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ground = report["ground_truth"]
    print(
        f"test success={ground['success_rate']:.2f} "
        f"pose_drop={report['pose_drop']:.2f} "
        f"odometry={report['odometry']['success_rate']:.2f} "
        f"ready={report['ready_for_particle_filter']}"
    )
    print(f"saved={out}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the frozen-policy gates.")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "ppo_best.zip")
    return parser.parse_args()


if __name__ == "__main__":
    main()
