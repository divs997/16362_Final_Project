"""Fixed validation and test trips.

The lists are drawn once and then reused for every pose source. Training may
read them only to avoid resampling the same start and goal.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from nav.env import experiment_room
from nav.grid import OccupancyGrid
from nav.robot import RobotState


@dataclass(frozen=True)
class Trial:
    start_x: float
    start_y: float
    start_yaw: float
    goal_x: float
    goal_y: float
    sensor_seed: int
    odom_seed: int

    def start(self) -> RobotState:
        return RobotState(self.start_x, self.start_y, self.start_yaw)

    def goal(self) -> tuple[float, float]:
        return self.goal_x, self.goal_y

    def forbidden_key(self) -> tuple[float, float, float, float]:
        return (self.start_x, self.start_y, self.goal_x, self.goal_y)


def generate_trials(
    n_validation: int = 20,
    n_test: int = 30,
    seed: int = 362,
    min_separation: float = 4.0,
    grid: OccupancyGrid | None = None,
    radius: float = 0.2,
) -> dict[str, list[Trial]]:
    """Draw two disjoint lists. The same seed always reproduces them."""
    room = grid if grid is not None else experiment_room()
    rng = np.random.default_rng(seed)
    accepted: list[Trial] = []
    needed = n_validation + n_test
    for _ in range(needed * 200):
        if len(accepted) >= needed:
            break
        start_x, start_y = _sample_xy(room, radius, rng)
        goal_x, goal_y = _sample_xy(room, radius, rng)
        if math.hypot(goal_x - start_x, goal_y - start_y) < min_separation:
            continue
        if _near_existing(accepted, start_x, start_y, goal_x, goal_y):
            continue
        accepted.append(
            Trial(
                start_x=start_x,
                start_y=start_y,
                start_yaw=float(rng.uniform(-math.pi, math.pi)),
                goal_x=goal_x,
                goal_y=goal_y,
                sensor_seed=int(rng.integers(0, 2**31 - 1)),
                odom_seed=int(rng.integers(0, 2**31 - 1)),
            )
        )
    if len(accepted) < needed:
        raise RuntimeError(f"only sampled {len(accepted)} of {needed} trips")
    return {
        "validation": accepted[:n_validation],
        "test": accepted[n_validation:],
    }


def save_trials(path: Path, trials: dict[str, list[Trial]], seed: int = 362) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "min_separation_m": 4.0,
        "validation": [asdict(trial) for trial in trials["validation"]],
        "test": [asdict(trial) for trial in trials["test"]],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_trials(path: Path) -> dict[str, list[Trial]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "validation": [_trial_from_dict(item) for item in payload["validation"]],
        "test": [_trial_from_dict(item) for item in payload["test"]],
    }


def load_or_create_trials(path: Path) -> dict[str, list[Trial]]:
    """Load the saved lists. Create them on the first call and then leave them fixed."""
    if path.exists():
        return load_trials(path)
    trials = generate_trials()
    save_trials(path, trials)
    return trials


def _trial_from_dict(item: dict) -> Trial:
    return Trial(
        start_x=float(item["start_x"]),
        start_y=float(item["start_y"]),
        start_yaw=float(item["start_yaw"]),
        goal_x=float(item["goal_x"]),
        goal_y=float(item["goal_y"]),
        sensor_seed=int(item["sensor_seed"]),
        odom_seed=int(item["odom_seed"]),
    )


def _sample_xy(grid: OccupancyGrid, radius: float, rng: np.random.Generator) -> tuple[float, float]:
    margin = radius + grid.resolution
    x0 = grid.origin_x + margin
    y0 = grid.origin_y + margin
    x1 = grid.origin_x + grid.width * grid.resolution - margin
    y1 = grid.origin_y + grid.height * grid.resolution - margin
    for _ in range(1000):
        x = float(rng.uniform(x0, x1))
        y = float(rng.uniform(y0, y1))
        if not grid.in_collision(x, y, radius):
            return x, y
    raise RuntimeError("could not sample a free pose")


def generate_disjoint_trials(
    existing: list[Trial],
    n: int = 30,
    seed: int = 3621,
    min_separation: float = 4.0,
    near_m: float = 1.0,
) -> list[Trial]:
    """Draw trips that are not the same pair as a saved trip or each other.

    A pair is the same when its start and its goal are both within ``near_m``.
    The confirmatory exam uses 1 m so it is not a repeat of ``data/trials.json``.
    """
    if n < 1:
        raise ValueError("n must be positive")
    if near_m <= 0:
        raise ValueError("near_m must be positive")
    room = experiment_room()
    rng = np.random.default_rng(seed)
    accepted: list[Trial] = []
    occupied = list(existing)
    for _ in range(n * 400):
        if len(accepted) >= n:
            break
        start_x, start_y = _sample_xy(room, 0.2, rng)
        goal_x, goal_y = _sample_xy(room, 0.2, rng)
        if math.hypot(goal_x - start_x, goal_y - start_y) < min_separation:
            continue
        if _near_existing(occupied, start_x, start_y, goal_x, goal_y, near_m=near_m):
            continue
        trial = Trial(
            start_x=start_x,
            start_y=start_y,
            start_yaw=float(rng.uniform(-math.pi, math.pi)),
            goal_x=goal_x,
            goal_y=goal_y,
            sensor_seed=int(rng.integers(0, 2**31 - 1)),
            odom_seed=int(rng.integers(0, 2**31 - 1)),
        )
        accepted.append(trial)
        occupied.append(trial)
    if len(accepted) < n:
        raise RuntimeError(f"only sampled {len(accepted)} of {n} confirmatory trips")
    return accepted


def _near_existing(
    accepted: list[Trial],
    start_x: float,
    start_y: float,
    goal_x: float,
    goal_y: float,
    near_m: float = 0.5,
) -> bool:
    for trial in accepted:
        start_near = math.hypot(start_x - trial.start_x, start_y - trial.start_y) < near_m
        goal_near = math.hypot(goal_x - trial.goal_x, goal_y - trial.goal_y) < near_m
        if start_near and goal_near:
            return True
    return False
