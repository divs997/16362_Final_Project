"""Range scan in a 3D room.

Beams are ordered by elevation, and within an elevation by azimuth. Azimuth 0
points along the robot's heading. The same angles are used for a real
measurement and for the ranges a particle filter expects.
"""

from __future__ import annotations

import numpy as np

from nav.scene3d import Scene3D


class RangeSensor3D:
    """Fixed beams on a ground robot, with optional Gaussian range noise."""

    def __init__(
        self,
        scene: Scene3D,
        *,
        n_azimuth: int = 16,
        elevations: tuple[float, ...] = (-0.20, 0.0, 0.35),
        max_range: float = 6.0,
        sensor_z: float = 0.30,
        sigma: float = 0.05,
        seed: int = 0,
    ) -> None:
        if n_azimuth < 1:
            raise ValueError("n_azimuth must be positive")
        if max_range <= 0:
            raise ValueError("max_range must be positive")
        if sigma < 0:
            raise ValueError("sensor noise must be non-negative")
        if not 0.0 < sensor_z < scene.height:
            raise ValueError("sensor_z must lie inside the room")
        self.scene = scene
        self.n_azimuth = int(n_azimuth)
        self.elevations = tuple(float(e) for e in elevations)
        self.max_range = float(max_range)
        self.sensor_z = float(sensor_z)
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)
        self.azimuths = np.linspace(-np.pi, np.pi, self.n_azimuth, endpoint=False)
        self.body_directions = _body_directions(self.azimuths, self.elevations)

    @property
    def n_beams(self) -> int:
        return int(self.body_directions.shape[0])

    def scan(self, x: np.ndarray, y: np.ndarray, yaw: np.ndarray) -> np.ndarray:
        """Noise-free ranges for one pose or for a batch. Shape ``(n_beams,)`` or ``(n, n_beams)``."""
        xs = np.atleast_1d(np.asarray(x, dtype=np.float64))
        ys = np.atleast_1d(np.asarray(y, dtype=np.float64))
        yaws = np.atleast_1d(np.asarray(yaw, dtype=np.float64))
        if xs.shape != ys.shape or xs.shape != yaws.shape:
            raise ValueError("x, y, and yaw must have the same shape")
        n = xs.shape[0]
        beams = self.n_beams
        origins = np.zeros((n * beams, 3), dtype=np.float64)
        origins[:, 0] = np.repeat(xs, beams)
        origins[:, 1] = np.repeat(ys, beams)
        origins[:, 2] = self.sensor_z
        directions = _world_directions(self.body_directions, yaws)
        ranges = self.scene.raycast(origins, directions, self.max_range).reshape(n, beams)
        if np.ndim(x) == 0:
            return ranges[0]
        return ranges

    def measure(self, x: float, y: float, yaw: float) -> np.ndarray:
        """One noisy scan from the true robot, clipped to ``[0, max_range]``."""
        ranges = self.scan(x, y, yaw).astype(np.float64, copy=True)
        if self.sigma > 0:
            ranges += self.rng.normal(0.0, self.sigma, size=ranges.shape)
        return np.clip(ranges, 0.0, self.max_range)


def _body_directions(azimuths: np.ndarray, elevations: tuple[float, ...]) -> np.ndarray:
    directions = []
    for elevation in elevations:
        horizontal = np.cos(elevation)
        for azimuth in azimuths:
            directions.append(
                (
                    horizontal * np.cos(azimuth),
                    horizontal * np.sin(azimuth),
                    np.sin(elevation),
                )
            )
    return np.asarray(directions, dtype=np.float64)


def _world_directions(body: np.ndarray, yaws: np.ndarray) -> np.ndarray:
    """Rotate body-frame beams by each yaw. Result shape is ``(n * n_beams, 3)``."""
    cos = np.repeat(np.cos(yaws), body.shape[0])
    sin = np.repeat(np.sin(yaws), body.shape[0])
    tiled = np.tile(body, (yaws.shape[0], 1))
    world = np.empty_like(tiled)
    world[:, 0] = cos * tiled[:, 0] - sin * tiled[:, 1]
    world[:, 1] = sin * tiled[:, 0] + cos * tiled[:, 1]
    world[:, 2] = tiled[:, 2]
    return world
