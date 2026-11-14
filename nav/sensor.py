"""Range scan on an occupancy grid.

Each beam is marched in steps of half a cell. The returned distance is the
first sample that lands in an occupied cell, or ``max_range`` if none does.
That distance is quantized to the march step.
"""

from __future__ import annotations

import math

import numpy as np

from nav.grid import OccupancyGrid


def scan(
    grid: OccupancyGrid,
    x: float,
    y: float,
    yaw: float,
    *,
    n_beams: int = 16,
    fov: float = 2.0 * math.pi,
    max_range: float = 5.0,
) -> np.ndarray:
    """Return ``n_beams`` ranges (meters) centered on ``yaw``."""
    if n_beams < 1:
        raise ValueError("n_beams must be positive")
    if fov <= 0 or fov > 2.0 * math.pi + 1e-6:
        raise ValueError("fov must be in (0, 2 pi]")
    if max_range <= 0:
        raise ValueError("max_range must be positive")

    step = min(grid.resolution * 0.5, max_range)
    angles = _beam_angles(yaw, n_beams, fov)
    return _march_all(grid, x, y, angles, step, max_range)


def _beam_angles(yaw: float, n_beams: int, fov: float) -> np.ndarray:
    if n_beams == 1:
        return np.array([yaw], dtype=np.float64)
    # A full turn leaves the endpoint off so the first beam is not repeated.
    if fov >= 2.0 * math.pi - 1e-8:
        offsets = np.linspace(-math.pi, math.pi, n_beams, endpoint=False)
    else:
        offsets = np.linspace(-fov / 2.0, fov / 2.0, n_beams)
    return yaw + offsets


def _march_all(
    grid: OccupancyGrid,
    x: float,
    y: float,
    angles: np.ndarray,
    step: float,
    max_range: float,
) -> np.ndarray:
    """Same samples as a per-beam march: step, 2 step, ... up to max_range."""
    n_samples = int(math.floor((max_range + 1e-9) / step))
    if n_samples < 1:
        return np.full(angles.shape[0], max_range, dtype=np.float32)
    distances = step * np.arange(1, n_samples + 1, dtype=np.float64)
    distances = distances[distances <= max_range + 1e-9]
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    xs = x + distances[:, None] * cos_a[None, :]
    ys = y + distances[:, None] * sin_a[None, :]
    occupied = _occupied_mask(grid, xs, ys)
    any_hit = occupied.any(axis=0)
    first = occupied.argmax(axis=0)
    ranges = np.full(angles.shape[0], max_range, dtype=np.float32)
    ranges[any_hit] = distances[first[any_hit]].astype(np.float32)
    return ranges


def _occupied_mask(grid: OccupancyGrid, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    ix = np.floor((xs - grid.origin_x) / grid.resolution).astype(np.int32)
    iy = np.floor((ys - grid.origin_y) / grid.resolution).astype(np.int32)
    outside = (ix < 0) | (iy < 0) | (ix >= grid.width) | (iy >= grid.height)
    ix = np.clip(ix, 0, grid.width - 1)
    iy = np.clip(iy, 0, grid.height - 1)
    return outside | (grid.grid[iy, ix] != 0)
