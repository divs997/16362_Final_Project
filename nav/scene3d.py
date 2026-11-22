"""Axis-aligned 3D room for range sensing and ground-robot collision.

The robot drives on the floor. Its pose is still ``(x, y, yaw)``. Obstacles
have height, so a beam can pass over a low box or under a hanging board.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nav.robot import RobotState, propagate


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in meters. ``xmin <= x <= xmax``, and likewise for y, z."""

    xmin: float
    ymin: float
    zmin: float
    xmax: float
    ymax: float
    zmax: float

    def __post_init__(self) -> None:
        if self.xmax < self.xmin or self.ymax < self.ymin or self.zmax < self.zmin:
            raise ValueError("box is inverted")


class Scene3D:
    """Closed room plus interior boxes. Rays stop on the first surface."""

    def __init__(
        self,
        width: float,
        depth: float,
        height: float,
        obstacles: list[Box] | None = None,
        goal: tuple[float, float] = (1.0, 1.0),
        wall: float = 0.2,
    ) -> None:
        if width <= 0 or depth <= 0 or height <= 0:
            raise ValueError("room dimensions must be positive")
        if wall <= 0:
            raise ValueError("wall thickness must be positive")
        self.width = float(width)
        self.depth = float(depth)
        self.height = float(height)
        self.goal = (float(goal[0]), float(goal[1]))
        self.obstacles = list(obstacles or [])
        self.boxes = _shell(self.width, self.depth, self.height, wall) + self.obstacles
        self._mins = np.array([[b.xmin, b.ymin, b.zmin] for b in self.boxes], dtype=np.float64)
        self._maxs = np.array([[b.xmax, b.ymax, b.zmax] for b in self.boxes], dtype=np.float64)

    def raycast(self, origins: np.ndarray, directions: np.ndarray, max_range: float) -> np.ndarray:
        """Distance to the first box along each ray, or ``max_range`` on a miss.

        ``origins`` and ``directions`` have shape ``(n, 3)``. Directions need not
        be unit length; the returned distance is in meters along the ray.
        """
        if max_range <= 0:
            raise ValueError("max_range must be positive")
        origins = np.asarray(origins, dtype=np.float64)
        directions = np.asarray(directions, dtype=np.float64)
        if origins.shape != directions.shape or origins.ndim != 2 or origins.shape[1] != 3:
            raise ValueError("origins and directions must have shape (n, 3)")
        return _raycast(origins, directions, self._mins, self._maxs, max_range)

    def collides(self, x: float, y: float, radius: float, body_height: float) -> bool:
        """True when a vertical cylinder of this radius and height overlaps a box."""
        if radius < 0 or body_height <= 0:
            raise ValueError("radius must be non-negative and body height positive")
        if x - radius < 0 or y - radius < 0 or x + radius > self.width or y + radius > self.depth:
            return True
        for box in self.boxes:
            if box.zmax <= 0 or box.zmin >= body_height:
                continue
            nearest_x = min(max(x, box.xmin), box.xmax)
            nearest_y = min(max(y, box.ymin), box.ymax)
            if (x - nearest_x) ** 2 + (y - nearest_y) ** 2 <= radius ** 2:
                return True
        return False

    def body_gap(self, x: float, y: float, radius: float, body_height: float) -> float:
        """Meters between the cylinder and the nearest box the body can touch."""
        if radius < 0 or body_height <= 0:
            raise ValueError("radius must be non-negative and body height positive")
        gap = float("inf")
        for box in self.boxes:
            if box.zmax <= 0.0 or box.zmin >= body_height:
                continue
            nearest_x = min(max(x, box.xmin), box.xmax)
            nearest_y = min(max(y, box.ymin), box.ymax)
            gap = min(gap, float(np.hypot(x - nearest_x, y - nearest_y)) - radius)
        return gap

    def drive(
        self,
        state: RobotState,
        v: float,
        omega: float,
        dt: float,
        radius: float,
        body_height: float,
    ) -> tuple[RobotState, bool]:
        """Step the true robot. On contact the pose stays put and the flag is True."""
        proposed = propagate(state, v, omega, dt)
        if self.collides(proposed.x, proposed.y, radius, body_height):
            return state, True
        return proposed, False


def experiment_room() -> Scene3D:
    """Ten-by-eight room, 2.5 m tall, with the same floor plan as the 2D testbed.

    The bar is full height. The side box is only 0.2 m tall, so a horizontal
    beam at sensor height passes over it. A board hangs at 1.0 m, so the robot
    drives under it while an upward beam hits it.
    """
    return Scene3D(
        10.0,
        8.0,
        2.5,
        obstacles=[
            Box(4.0, 1.5, 0.0, 4.6, 5.5, 2.5),
            Box(7.2, 1.2, 0.0, 8.4, 2.4, 0.2),
            Box(1.5, 4.0, 1.0, 3.5, 7.0, 2.5),
        ],
        goal=(8.0, 6.5),
    )


def _shell(width: float, depth: float, height: float, wall: float) -> list[Box]:
    t = wall
    return [
        Box(-t, -t, 0.0, 0.0, depth + t, height),
        Box(width, -t, 0.0, width + t, depth + t, height),
        Box(0.0, -t, 0.0, width, 0.0, height),
        Box(0.0, depth, 0.0, width, depth + t, height),
        Box(-t, -t, -t, width + t, depth + t, 0.0),
        Box(-t, -t, height, width + t, depth + t, height + t),
    ]


def _raycast(
    origins: np.ndarray,
    directions: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
    max_range: float,
) -> np.ndarray:
    """Slab test. Distance is ``max(t_enter, 0)`` when the ray overlaps a box."""
    safe = np.where(np.abs(directions) < 1e-12, np.copysign(1e-12, directions), directions)
    inv = (1.0 / safe)[:, None, :]
    t0 = (mins[None, :, :] - origins[:, None, :]) * inv
    t1 = (maxs[None, :, :] - origins[:, None, :]) * inv
    tenter = np.max(np.minimum(t0, t1), axis=2)
    texit = np.min(np.maximum(t0, t1), axis=2)
    hit = (texit >= np.maximum(tenter, 0.0)) & (tenter <= max_range) & (texit >= 0.0)
    dist = np.where(hit, np.maximum(tenter, 0.0), np.inf)
    return np.minimum(np.min(dist, axis=1), max_range)
