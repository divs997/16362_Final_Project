"""Roll out a frozen policy on a fixed list of trips."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

from nav.env import NavEnv
from nav.pose import PoseSource
from nav.trials import Trial


@dataclass
class TrialRecord:
    success: bool
    collided: bool
    timed_out: bool
    steps: int
    time_s: float
    final_dist: float
    position_rmse: float
    yaw_error: float
    min_clearance: float
    mean_update_ms: float

    def as_dict(self) -> dict[str, float | bool | int]:
        return asdict(self)


def run_trials(
    policy: Any,
    trials: list[Trial],
    source_for: Callable[[Trial], PoseSource],
    *,
    sensor_sigma: float = 0.05,
    env: NavEnv | None = None,
) -> list[TrialRecord]:
    world = env if env is not None else NavEnv(sensor_sigma=sensor_sigma)
    world.sensor_sigma = sensor_sigma
    records = []
    for trial in trials:
        world.pose_source = source_for(trial)
        records.append(_run_one(world, policy, trial))
    return records


def summarize(records: list[TrialRecord]) -> dict[str, float | int | None]:
    successes = [record.success for record in records]
    n = len(records)
    k = int(sum(successes))
    low, high = wilson_interval(k, n)
    success_times = [record.time_s for record in records if record.success]
    return {
        "n": n,
        "successes": k,
        "success_rate": k / n if n else 0.0,
        "wilson_low": low,
        "wilson_high": high,
        "collision_rate": float(np.mean([record.collided for record in records])) if n else 0.0,
        "timeout_rate": float(np.mean([record.timed_out for record in records])) if n else 0.0,
        "position_rmse": float(np.mean([record.position_rmse for record in records])) if n else 0.0,
        "yaw_error": float(np.mean([record.yaw_error for record in records])) if n else 0.0,
        "min_clearance": float(np.mean([record.min_clearance for record in records])) if n else 0.0,
        "median_success_time_s": float(np.median(success_times)) if success_times else None,
        "mean_final_dist": float(np.mean([record.final_dist for record in records])) if n else 0.0,
        "mean_update_ms": float(np.mean([record.mean_update_ms for record in records])) if n else 0.0,
    }


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a success count."""
    if n <= 0:
        return 0.0, 0.0
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = z * math.sqrt((p * (1.0 - p) / n) + z2 / (4.0 * n * n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def paired_bootstrap_diff(
    first: list[bool],
    second: list[bool],
    *,
    seed: int = 0,
    n_boot: int = 2000,
) -> dict[str, float]:
    """95% bootstrap interval for the paired difference mean(first) - mean(second)."""
    if len(first) != len(second) or not first:
        raise ValueError("paired outcomes must be the same non-empty length")
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(left)
    draws = rng.integers(0, n, size=(n_boot, n))
    diffs = left[draws].mean(axis=1) - right[draws].mean(axis=1)
    return {
        "diff": float(left.mean() - right.mean()),
        "low": float(np.quantile(diffs, 0.025)),
        "high": float(np.quantile(diffs, 0.975)),
    }


def _run_one(env: NavEnv, policy: Any, trial: Trial) -> TrialRecord:
    observation, info = env.reset(
        options={
            "start": trial.start(),
            "goal": trial.goal(),
            "sensor_seed": trial.sensor_seed,
        }
    )
    errors: list[float] = []
    yaw_errors: list[float] = []
    clearances: list[float] = []
    update_times: list[float] = []

    def remember(step_info: dict) -> None:
        true_x, true_y, true_yaw = step_info["true_pose"]
        est_x, est_y, est_yaw = step_info["estimate"]
        errors.append(math.hypot(est_x - true_x, est_y - true_y))
        yaw_errors.append(abs(math.atan2(math.sin(est_yaw - true_yaw), math.cos(est_yaw - true_yaw))))
        clearances.append(env.grid.distance_to_occupied(true_x, true_y) - env.radius)
        update_times.append(float(step_info["update_s"]))

    remember(info)
    steps = 0
    done = False
    while not done:
        action, _ = policy.predict(observation, deterministic=True)
        observation, _reward, terminated, truncated, info = env.step(action)
        remember(info)
        steps += 1
        done = terminated or truncated
    position = np.asarray(errors, dtype=np.float64)
    return TrialRecord(
        success=bool(info["success"]),
        collided=bool(info["collided"]),
        timed_out=not bool(info["success"]) and not bool(info["collided"]),
        steps=steps,
        time_s=steps * env.dt,
        final_dist=float(info["dist"]),
        position_rmse=float(np.sqrt(np.mean(position**2))),
        yaw_error=float(np.mean(yaw_errors)),
        min_clearance=float(np.min(clearances)),
        mean_update_ms=float(np.mean(update_times) * 1000.0),
    )
