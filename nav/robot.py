"""Planar unicycle: forward speed v (m/s) and yaw rate omega (rad/s)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from nav.grid import OccupancyGrid


@dataclass(frozen=True)
class RobotState:
    x: float
    y: float
    yaw: float


def propagate(state: RobotState, v: float, omega: float, dt: float) -> RobotState:
    """Exact step for constant forward speed and yaw rate. Yaw stays in (-pi, pi]."""
    if dt < 0:
        raise ValueError("dt must be non-negative")
    if dt == 0 or (v == 0 and omega == 0):
        return RobotState(state.x, state.y, _wrap(state.yaw))
    if abs(omega) < 1e-8:
        return RobotState(
            state.x + v * math.cos(state.yaw) * dt,
            state.y + v * math.sin(state.yaw) * dt,
            _wrap(state.yaw),
        )
    yaw = state.yaw + omega * dt
    return RobotState(
        state.x + (v / omega) * (math.sin(yaw) - math.sin(state.yaw)),
        state.y + (v / omega) * (math.cos(state.yaw) - math.cos(yaw)),
        _wrap(yaw),
    )


def move(
    state: RobotState,
    v: float,
    omega: float,
    dt: float,
    grid: OccupancyGrid,
    radius: float,
) -> tuple[RobotState, bool]:
    """Step the robot. On collision the pose stays put and the flag is True."""
    proposed = propagate(state, v, omega, dt)
    if grid.in_collision(proposed.x, proposed.y, radius):
        return state, True
    return proposed, False


def _wrap(yaw: float) -> float:
    return math.atan2(math.sin(yaw), math.cos(yaw))
