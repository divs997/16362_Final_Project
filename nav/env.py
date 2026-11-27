"""Point-goal navigation used to train and freeze one PPO policy.

The 2D room observation, in order:
    estimated x / width, estimated y / height, cos(yaw), sin(yaw),
    goal x / width, goal y / height,
    distance to the goal / map diagonal,
    cos(bearing), sin(bearing),
    range readings / max_range.

The 3D room observation keeps the goal arrow and the laser only:
    distance to the goal / map diagonal,
    cos(bearing), sin(bearing),
    range readings / max_range.

A policy range shorter than the sensor clips those readings. The pose source
still receives the full scan, so a particle filter can localize with it.

Bearing and distance are computed from the estimated pose, so a worse pose
source points the robot the wrong way. Absolute coordinates are left out of
the 3D observation, because a long laser scan plus the goal's coordinates lets
the policy ignore that arrow. The range readings always come from the true
pose: the sensor measures the room. Reward uses the true distance. A crash or
a reached goal ends the episode.
"""

from __future__ import annotations

import math
import time
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from nav.grid import OccupancyGrid, make_room
from nav.pose import GroundTruthSource, PoseSource
from nav.robot import RobotState, move
from nav.scene3d import Scene3D
from nav.sensor import scan
from nav.sensor3d import RangeSensor3D


def experiment_room() -> OccupancyGrid:
    """Ten-by-eight room. The bar forces a detour; the side block breaks symmetry."""
    return make_room(
        10.0,
        8.0,
        resolution=0.1,
        obstacles=[
            (4.0, 1.5, 4.6, 5.5),
            (7.2, 1.2, 8.4, 2.4),
        ],
    )


def build_observation(
    estimate: RobotState,
    goal_x: float,
    goal_y: float,
    ranges: np.ndarray,
    grid: OccupancyGrid,
    max_range: float,
) -> np.ndarray:
    """Policy input from an estimated pose, a known goal, and true ranges."""
    width = grid.width * grid.resolution
    height = grid.height * grid.resolution
    return _pose_and_ranges(estimate, goal_x, goal_y, ranges, width, height, max_range)


def build_bearing_observation(
    estimate: RobotState,
    goal_x: float,
    goal_y: float,
    ranges: np.ndarray,
    width: float,
    depth: float,
    max_range: float,
) -> np.ndarray:
    """Distance and bearing from the estimate, then the true range scan."""
    diagonal = math.hypot(width, depth)
    dx = goal_x - estimate.x
    dy = goal_y - estimate.y
    dist = math.hypot(dx, dy)
    bearing = math.atan2(dy, dx) - estimate.yaw
    features = np.array(
        [dist / diagonal, math.cos(bearing), math.sin(bearing)],
        dtype=np.float32,
    )
    normalized = np.asarray(ranges, dtype=np.float32) / np.float32(max_range)
    return np.concatenate([features, normalized])


def _pose_and_ranges(
    estimate: RobotState,
    goal_x: float,
    goal_y: float,
    ranges: np.ndarray,
    width: float,
    depth: float,
    max_range: float,
) -> np.ndarray:
    diagonal = math.hypot(width, depth)
    dx = goal_x - estimate.x
    dy = goal_y - estimate.y
    dist = math.hypot(dx, dy)
    bearing = math.atan2(dy, dx) - estimate.yaw
    features = np.array(
        [
            estimate.x / width,
            estimate.y / depth,
            math.cos(estimate.yaw),
            math.sin(estimate.yaw),
            goal_x / width,
            goal_y / depth,
            dist / diagonal,
            math.cos(bearing),
            math.sin(bearing),
        ],
        dtype=np.float32,
    )
    normalized = np.asarray(ranges, dtype=np.float32) / np.float32(max_range)
    return np.concatenate([features, normalized])


class NavEnv(gym.Env):
    """Unicycle point-goal task. The pose source is the only belief about location."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        grid: OccupancyGrid | None = None,
        pose_source: PoseSource | None = None,
        scene: Scene3D | None = None,
        *,
        radius: float = 0.2,
        body_height: float = 0.45,
        dt: float = 0.1,
        v_max: float = 0.8,
        omega_max: float = 1.5,
        n_beams: int = 16,
        fov: float = 2.0 * math.pi,
        max_range: float = 6.0,
        policy_range: float | None = None,
        goal_radius: float = 0.4,
        min_goal_dist: float = 4.0,
        max_steps: int = 250,
        step_cost: float = 0.01,
        collision_penalty: float = 2.0,
        success_bonus: float = 10.0,
        sensor_sigma: float = 0.05,
        forbidden: tuple[tuple[float, float, float, float], ...] = (),
    ) -> None:
        super().__init__()
        self.scene = scene
        self.sensor: RangeSensor3D | None = None
        if scene is not None:
            self.grid = None
            self.sensor = RangeSensor3D(scene, sigma=sensor_sigma, max_range=max_range)
            n_beams = self.sensor.n_beams
        else:
            self.grid = grid if grid is not None else experiment_room()
        self.pose_source = pose_source if pose_source is not None else GroundTruthSource()
        self.radius = radius
        self.body_height = body_height
        self.dt = dt
        self.v_max = v_max
        self.omega_max = omega_max
        self.n_beams = n_beams
        self.fov = fov
        if policy_range is not None and (policy_range <= 0.0 or policy_range > max_range):
            raise ValueError("policy_range must be positive and no larger than max_range")
        self.max_range = max_range
        self.policy_range = None if policy_range is None else float(policy_range)
        self.goal_radius = goal_radius
        self.min_goal_dist = min_goal_dist
        self.max_steps = max_steps
        self.step_cost = step_cost
        self.collision_penalty = collision_penalty
        self.success_bonus = success_bonus
        self.sensor_sigma = sensor_sigma
        self.forbidden = forbidden

        n_pose = 3 if scene is not None else 9
        self.observation_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(n_pose + n_beams,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([0.0, -omega_max], dtype=np.float32),
            high=np.array([v_max, omega_max], dtype=np.float32),
            dtype=np.float32,
        )
        self.state = RobotState(0.0, 0.0, 0.0)
        self.estimate = RobotState(0.0, 0.0, 0.0)
        self.goal_x = 0.0
        self.goal_y = 0.0
        self.steps = 0
        self._sensor_rng = np.random.default_rng(0)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        if "start" in options:
            self.state = options["start"]
        else:
            self.state, goal = self._sample_start_goal()
            self.goal_x, self.goal_y = goal
        if "goal" in options:
            self.goal_x, self.goal_y = options["goal"]
        if "sensor_seed" in options:
            sensor_seed = int(options["sensor_seed"])
        else:
            sensor_seed = int(self.np_random.integers(0, 2**31 - 1))
        self._sensor_rng = np.random.default_rng(sensor_seed)
        if self.sensor is not None:
            self.sensor.sigma = self.sensor_sigma
            self.sensor.rng = self._sensor_rng
        self.steps = 0
        ranges = self._sense()
        started = time.perf_counter()
        if self.pose_source.uses_true_pose:
            self.pose_source.inform_true(self.state)
        self.estimate = self.pose_source.reset(self.state)
        update_s = time.perf_counter() - started
        return self._observe(ranges), self._info(update_s, collided=False, success=False)

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        command = np.asarray(action, dtype=np.float32)
        v = float(np.clip(command[0], self.action_space.low[0], self.action_space.high[0]))
        omega = float(np.clip(command[1], self.action_space.low[1], self.action_space.high[1]))
        clipped = np.array([v, omega], dtype=np.float32)
        previous = self._goal_dist()
        if self.scene is not None:
            self.state, collided = self.scene.drive(
                self.state, v, omega, dt=self.dt, radius=self.radius, body_height=self.body_height
            )
        else:
            self.state, collided = move(
                self.state, v, omega, dt=self.dt, grid=self.grid, radius=self.radius
            )
        ranges = self._sense()
        started = time.perf_counter()
        if self.pose_source.uses_true_pose:
            self.pose_source.inform_true(self.state)
        self.estimate = self.pose_source.step(clipped, ranges, self.dt)
        update_s = time.perf_counter() - started
        dist = self._goal_dist()
        self.steps += 1
        success = (not collided) and dist <= self.goal_radius
        reward = (previous - dist) - self.step_cost
        if collided:
            reward -= self.collision_penalty
        elif success:
            reward += self.success_bonus
        terminated = collided or success
        truncated = self.steps >= self.max_steps and not terminated
        observation = self._observe(ranges)
        return observation, float(reward), terminated, truncated, self._info(update_s, collided, success)

    def body_gap(self, x: float, y: float) -> float:
        """Clearance between the body and the nearest obstacle it can touch."""
        if self.scene is not None:
            return self.scene.body_gap(x, y, self.radius, self.body_height)
        return self.grid.distance_to_occupied(x, y) - self.radius

    def _observe(self, ranges: np.ndarray) -> np.ndarray:
        seen, scale = self._policy_scan(ranges)
        if self.scene is not None:
            return build_bearing_observation(
                self.estimate,
                self.goal_x,
                self.goal_y,
                seen,
                self.scene.width,
                self.scene.depth,
                scale,
            )
        return build_observation(
            self.estimate,
            self.goal_x,
            self.goal_y,
            seen,
            self.grid,
            scale,
        )

    def _policy_scan(self, ranges: np.ndarray) -> tuple[np.ndarray, float]:
        """Ranges the policy sees. The pose source keeps the unclipped scan."""
        if self.policy_range is None:
            return ranges, self.max_range
        clipped = np.minimum(np.asarray(ranges, dtype=np.float32), np.float32(self.policy_range))
        return clipped, self.policy_range

    def _sense(self) -> np.ndarray:
        if self.sensor is not None:
            return self.sensor.measure(self.state.x, self.state.y, self.state.yaw).astype(np.float32)
        ranges = scan(
            self.grid,
            self.state.x,
            self.state.y,
            self.state.yaw,
            n_beams=self.n_beams,
            fov=self.fov,
            max_range=self.max_range,
        )
        if self.sensor_sigma > 0:
            ranges = ranges + self._sensor_rng.normal(0.0, self.sensor_sigma, size=ranges.shape).astype(
                np.float32
            )
            ranges = np.clip(ranges, 0.0, self.max_range)
        return ranges.astype(np.float32)

    def _info(self, update_s: float, collided: bool, success: bool) -> dict[str, Any]:
        return {
            "dist": self._goal_dist(),
            "collided": collided,
            "success": success,
            "true_pose": (self.state.x, self.state.y, self.state.yaw),
            "estimate": (self.estimate.x, self.estimate.y, self.estimate.yaw),
            "update_s": update_s,
        }

    def _goal_dist(self) -> float:
        return math.hypot(self.goal_x - self.state.x, self.goal_y - self.state.y)

    def _sample_start_goal(self) -> tuple[RobotState, tuple[float, float]]:
        for _ in range(2000):
            x, y = self._sample_xy()
            goal_x, goal_y = self._sample_xy()
            if math.hypot(goal_x - x, goal_y - y) < self.min_goal_dist:
                continue
            if self._too_close(x, y, goal_x, goal_y):
                continue
            yaw = float(self.np_random.uniform(-math.pi, math.pi))
            return RobotState(x, y, yaw), (goal_x, goal_y)
        raise RuntimeError("could not sample a start and goal far enough apart")

    def _too_close(self, x: float, y: float, goal_x: float, goal_y: float) -> bool:
        for start_x, start_y, saved_goal_x, saved_goal_y in self.forbidden:
            start_near = math.hypot(x - start_x, y - start_y) < 0.5
            goal_near = math.hypot(goal_x - saved_goal_x, goal_y - saved_goal_y) < 0.5
            if start_near and goal_near:
                return True
        return False

    def _sample_xy(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self._free_bounds()
        for _ in range(1000):
            x = float(self.np_random.uniform(x0, x1))
            y = float(self.np_random.uniform(y0, y1))
            if self._free(x, y):
                return x, y
        raise RuntimeError("could not sample a free pose")

    def _free(self, x: float, y: float) -> bool:
        if self.scene is not None:
            return not self.scene.collides(x, y, self.radius, self.body_height)
        return not self.grid.in_collision(x, y, self.radius)

    def _free_bounds(self) -> tuple[float, float, float, float]:
        if self.scene is not None:
            margin = self.radius
            x0 = margin
            y0 = margin
            x1 = self.scene.width - margin
            y1 = self.scene.depth - margin
        else:
            margin = self.radius + self.grid.resolution
            x0 = self.grid.origin_x + margin
            y0 = self.grid.origin_y + margin
            x1 = self.grid.origin_x + self.grid.width * self.grid.resolution - margin
            y1 = self.grid.origin_y + self.grid.height * self.grid.resolution - margin
        if x1 <= x0 or y1 <= y0:
            raise ValueError("room is too small for the robot radius")
        return x0, y0, x1, y1
