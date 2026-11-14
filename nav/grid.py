"""Occupancy grid in world meters.

Cell (ix, iy) covers the half-open square
[origin_x + ix * resolution, origin_x + (ix + 1) * resolution) by
[origin_y + iy * resolution, origin_y + (iy + 1) * resolution).
grid[iy, ix] is 1 when that cell is occupied and 0 when it is free.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OccupancyGrid:
    grid: np.ndarray
    resolution: float
    origin_xy: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        self.grid = np.asarray(self.grid, dtype=np.uint8)
        if self.grid.ndim != 2:
            raise ValueError("grid must be a 2D array")
        if self.resolution <= 0:
            raise ValueError("resolution must be positive")
        self._obstacle_boxes_cache = None

    @property
    def width(self) -> int:
        return int(self.grid.shape[1])

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    @property
    def origin_x(self) -> float:
        return float(self.origin_xy[0])

    @property
    def origin_y(self) -> float:
        return float(self.origin_xy[1])

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        ix = int(np.floor((x - self.origin_x) / self.resolution))
        iy = int(np.floor((y - self.origin_y) / self.resolution))
        return ix, iy

    def in_bounds(self, x: float, y: float) -> bool:
        ix, iy = self.world_to_cell(x, y)
        return 0 <= ix < self.width and 0 <= iy < self.height

    def is_occupied(self, x: float, y: float) -> bool:
        if not self.in_bounds(x, y):
            return True
        ix, iy = self.world_to_cell(x, y)
        return bool(self.grid[iy, ix])

    def in_collision(self, x: float, y: float, radius: float) -> bool:
        """True when a disk of the given radius hits an occupied cell or leaves the map."""
        if radius < 0:
            raise ValueError("radius must be non-negative")
        if not self._disk_inside_map(x, y, radius):
            return True
        ix0, iy0 = self.world_to_cell(x - radius, y - radius)
        ix1, iy1 = self.world_to_cell(x + radius, y + radius)
        ix0 = max(0, ix0)
        iy0 = max(0, iy0)
        ix1 = min(self.width - 1, ix1)
        iy1 = min(self.height - 1, iy1)
        for iy in range(iy0, iy1 + 1):
            for ix in range(ix0, ix1 + 1):
                if self.grid[iy, ix] and _disk_hits_cell(
                    x, y, radius, ix, iy, self.resolution, self.origin_x, self.origin_y
                ):
                    return True
        return False

    def distance_to_occupied(self, x: float, y: float) -> float:
        """Meters from the point to the nearest occupied cell. Zero when inside one."""
        boxes = self._obstacle_boxes()
        if boxes is None:
            return float("inf")
        x0, y0, x1, y1 = boxes
        dx = np.maximum(np.maximum(x0 - x, 0.0), x - x1)
        dy = np.maximum(np.maximum(y0 - y, 0.0), y - y1)
        return float(np.min(np.hypot(dx, dy)))

    def _obstacle_boxes(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        if self._obstacle_boxes_cache is None:
            ys, xs = np.nonzero(self.grid)
            if len(xs) == 0:
                return None
            origin_x = self.origin_x
            origin_y = self.origin_y
            res = self.resolution
            x0 = origin_x + xs.astype(np.float64) * res
            y0 = origin_y + ys.astype(np.float64) * res
            self._obstacle_boxes_cache = (x0, y0, x0 + res, y0 + res)
        return self._obstacle_boxes_cache

    def _disk_inside_map(self, x: float, y: float, radius: float) -> bool:
        x_max = self.origin_x + self.width * self.resolution
        y_max = self.origin_y + self.height * self.resolution
        return (
            x - radius >= self.origin_x
            and y - radius >= self.origin_y
            and x + radius <= x_max
            and y + radius <= y_max
        )


def make_room(
    width: float,
    height: float,
    resolution: float = 0.1,
    obstacles: list[tuple[float, float, float, float]] | None = None,
) -> OccupancyGrid:
    """Axis-aligned room with a one-cell wall and optional obstacle rectangles.

    Each obstacle is (xmin, ymin, xmax, ymax) in world meters.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    nx = int(np.round(width / resolution))
    ny = int(np.round(height / resolution))
    if nx < 3 or ny < 3:
        raise ValueError("room must be at least three cells on each side")
    grid = np.zeros((ny, nx), dtype=np.uint8)
    grid[0, :] = 1
    grid[-1, :] = 1
    grid[:, 0] = 1
    grid[:, -1] = 1
    occupancy = OccupancyGrid(grid=grid, resolution=resolution, origin_xy=(0.0, 0.0))
    for box in obstacles or []:
        _fill_box(occupancy, *box)
    return occupancy


def _fill_box(
    occupancy: OccupancyGrid, xmin: float, ymin: float, xmax: float, ymax: float
) -> None:
    if xmax < xmin or ymax < ymin:
        raise ValueError("obstacle box is inverted")
    ix0 = max(0, int(np.floor(xmin / occupancy.resolution)))
    iy0 = max(0, int(np.floor(ymin / occupancy.resolution)))
    ix1 = min(occupancy.width, int(np.ceil(xmax / occupancy.resolution)))
    iy1 = min(occupancy.height, int(np.ceil(ymax / occupancy.resolution)))
    occupancy.grid[iy0:iy1, ix0:ix1] = 1


def _disk_hits_cell(
    x: float,
    y: float,
    radius: float,
    ix: int,
    iy: int,
    resolution: float,
    origin_x: float,
    origin_y: float,
) -> bool:
    cell_xmin = origin_x + ix * resolution
    cell_ymin = origin_y + iy * resolution
    nearest_x = min(max(x, cell_xmin), cell_xmin + resolution)
    nearest_y = min(max(y, cell_ymin), cell_ymin + resolution)
    return (x - nearest_x) ** 2 + (y - nearest_y) ** 2 <= radius ** 2
