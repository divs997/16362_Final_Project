"""Confirmatory rules from the audit. Earlier gate scores stay exploratory.

A driver is usable when, on a new exam list, true-pose arrivals are at least
80% and the 95% paired interval for the stuck-error gap lies entirely above
zero. The stuck error is one Gaussian offset, standard deviation 0.5 m and
0.4 rad, drawn once per trip and held until the trip ends.

The filter likelihood is locked from the scripted drives before any navigation
sweep. If the median effective sample size at 300 particles is below 2, the
independent-beam sum is degenerate and the locked model averages the beams.
"""

from __future__ import annotations

from typing import Any

CONFIRM_SEED = 3621
CONFIRM_NEAR_M = 1.0
BIAS_SIGMA_XY = 0.5
BIAS_SIGMA_YAW = 0.4
TRUE_POSE_GATE = 0.8
PARTICLE_COUNTS = (20, 50, 100, 250, 500)
LOCK_COUNT = 300
DEGENERATE_NEFF = 2.0


def choose_driver(reports: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the usable driver with the highest interval floor.

    A larger point gap does not win over a gap whose lower bound is higher.
    """
    usable = [report for report in reports if _usable(report)]
    if not usable:
        return None
    return max(usable, key=lambda report: float(report["bias_gap"]["low"]))


def lock_likelihood(rows: list[dict[str, Any]]) -> str:
    """Lock ``mean`` when the 300-particle sum model collapses, else ``sum``."""
    chosen = [row for row in rows if _is_lock_row(row)]
    if len(chosen) == 0:
        raise ValueError("the lock needs the 300-particle sum-likelihood drives")
    ordered = sorted(float(row["mean_neff"]) for row in chosen)
    mid = ordered[(len(ordered) - 1) // 2]
    if len(ordered) % 2 == 0:
        mid = 0.5 * (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2])
    if mid < DEGENERATE_NEFF:
        return "mean"
    return "sum"


def _usable(report: dict[str, Any]) -> bool:
    rate = float(report["ground_truth"]["success_rate"])
    low = float(report["bias_gap"]["low"])
    return rate >= TRUE_POSE_GATE and low > 0.0


def _is_lock_row(row: dict[str, Any]) -> bool:
    return int(row["n_particles"]) == LOCK_COUNT and row["likelihood"] == "sum"
