"""Gates that must pass before a particle-filter sweep means anything."""

from __future__ import annotations

from typing import Any

from nav.env import NavEnv
from nav.evaluate import paired_bootstrap_diff, run_trials, summarize
from nav.pose import GroundTruthSource, NoisyPoseSource, OdometrySource
from nav.trials import Trial

# Position and yaw noise for the sensitivity gate, from clean to the largest shake.
PERTURBATIONS = (
    (0.0, 0.0),
    (0.15, 0.1),
    (0.5, 0.4),
)
TEST_SUCCESS_GATE = 0.8
POSE_DROP_GATE = 0.15
ODOM_GAP_GATE = 0.10


def run_gates(
    policy: Any,
    test_trials: list[Trial],
    *,
    sensor_sigma: float = 0.05,
    odom_sigma_v: float = 0.05,
    odom_sigma_omega: float = 0.05,
    env: NavEnv | None = None,
) -> dict:
    """Score the frozen policy once. The test trips are not used to choose it."""
    if env is None:
        env = NavEnv(sensor_sigma=sensor_sigma)
    ground_truth = run_trials(
        policy,
        test_trials,
        lambda _trial: GroundTruthSource(),
        sensor_sigma=sensor_sigma,
        env=env,
    )
    gt_summary = summarize(ground_truth)

    perturbations = []
    for sigma_xy, sigma_yaw in PERTURBATIONS:
        records = run_trials(
            policy,
            test_trials,
            lambda trial, xy=sigma_xy, yaw=sigma_yaw: NoisyPoseSource(
                xy, yaw, seed=trial.sensor_seed + 9176
            ),
            sensor_sigma=sensor_sigma,
            env=env,
        )
        summary = summarize(records)
        summary["sigma_xy"] = sigma_xy
        summary["sigma_yaw"] = sigma_yaw
        perturbations.append(summary)

    clean = float(perturbations[0]["success_rate"])
    shaken = float(perturbations[-1]["success_rate"])
    pose_drop = clean - shaken

    odometry = _odometry(policy, test_trials, env, sensor_sigma, odom_sigma_v, odom_sigma_omega)
    doubled = None
    baseline = odometry
    gt_rate = float(gt_summary["success_rate"])
    if gt_rate - float(odometry["summary"]["success_rate"]) < ODOM_GAP_GATE:
        doubled = _odometry(
            policy,
            test_trials,
            env,
            sensor_sigma,
            odom_sigma_v * 2.0,
            odom_sigma_omega * 2.0,
        )
        baseline = doubled
    odom_rate = float(baseline["summary"]["success_rate"])

    comparison = paired_bootstrap_diff(
        [record.success for record in ground_truth],
        [record.success for record in baseline["records"]],
    )
    gates = {
        "test_success": gt_rate >= TEST_SUCCESS_GATE,
        "pose_sensitivity": pose_drop >= POSE_DROP_GATE,
        "odometry_weaker": gt_rate - odom_rate >= ODOM_GAP_GATE,
    }
    return {
        "ground_truth": gt_summary,
        "perturbation": perturbations,
        "pose_drop": pose_drop,
        "odometry": odometry["summary"],
        "odometry_doubled": None if doubled is None else doubled["summary"],
        "odometry_baseline": "doubled" if doubled is not None else "primary",
        "odometry_gap": comparison,
        "gates": gates,
        "ready_for_particle_filter": all(gates.values()),
    }


def _odometry(
    policy: Any,
    trials: list[Trial],
    env: NavEnv,
    sensor_sigma: float,
    sigma_v: float,
    sigma_omega: float,
) -> dict:
    records = run_trials(
        policy,
        trials,
        lambda trial: OdometrySource(trial.odom_seed, sigma_v=sigma_v, sigma_omega=sigma_omega),
        sensor_sigma=sensor_sigma,
        env=env,
    )
    summary = summarize(records)
    summary["sigma_v"] = sigma_v
    summary["sigma_omega"] = sigma_omega
    return {"records": records, "summary": summary}
