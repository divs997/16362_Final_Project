"""Pose sources for one frozen navigation policy.

Every source implements the same step: an action, the range readings, and the
timestep in, an estimated ``(x, y, yaw)`` out. The true pose is offered only to
sources that set ``uses_true_pose``. Odometry and a particle filter must not
read it.

Ground truth is used for training. Odometry is the weak baseline: it integrates
the commanded speed and yaw rate, including the command that a wall rejected,
plus Gaussian noise. A particle filter can subclass ``PoseSource`` later and
ignore ``inform_true``.
"""

from __future__ import annotations

import math

import numpy as np

from nav.robot import RobotState, propagate


class PoseSource:
    """Estimated pose used to build the policy observation."""

    uses_true_pose = False

    def reset(self, start: RobotState) -> RobotState:
        raise NotImplementedError

    def step(self, action: np.ndarray, ranges: np.ndarray, dt: float) -> RobotState:
        raise NotImplementedError

    def inform_true(self, true_pose: RobotState) -> None:
        """Receive the simulator pose. Sources with ``uses_true_pose`` use this."""


class GroundTruthSource(PoseSource):
    """Returns the simulator pose. Training and the ceiling condition use this."""

    uses_true_pose = True

    def __init__(self) -> None:
        self._pose = RobotState(0.0, 0.0, 0.0)

    def reset(self, start: RobotState) -> RobotState:
        self._pose = start
        return start

    def inform_true(self, true_pose: RobotState) -> None:
        self._pose = true_pose

    def step(self, action: np.ndarray, ranges: np.ndarray, dt: float) -> RobotState:
        return self._pose


class OdometrySource(PoseSource):
    """Integrate the commanded motion. A collision in the simulator is ignored."""

    uses_true_pose = False

    def __init__(
        self,
        seed: int,
        sigma_v: float = 0.05,
        sigma_omega: float = 0.05,
    ) -> None:
        if sigma_v < 0 or sigma_omega < 0:
            raise ValueError("odometry noise must be non-negative")
        self.sigma_v = sigma_v
        self.sigma_omega = sigma_omega
        self.rng = np.random.default_rng(seed)
        self.pose = RobotState(0.0, 0.0, 0.0)

    def reset(self, start: RobotState) -> RobotState:
        self.pose = start
        return start

    def step(self, action: np.ndarray, ranges: np.ndarray, dt: float) -> RobotState:
        v = float(action[0])
        omega = float(action[1])
        if self.sigma_v > 0:
            v += float(self.rng.normal(0.0, self.sigma_v))
        if self.sigma_omega > 0:
            omega += float(self.rng.normal(0.0, self.sigma_omega))
        self.pose = propagate(self.pose, v, omega, dt)
        return self.pose


class PersistentBiasSource(PoseSource):
    """True pose plus one Gaussian offset chosen at reset and held for the trip.

    The jitter source draws a new error every step, and those errors cancel.
    This source is the error a stuck estimate makes: the same mistake on every
    step. Zero noise returns the true pose and does not draw.
    """

    uses_true_pose = True

    def __init__(self, sigma_xy: float, sigma_yaw: float, seed: int) -> None:
        if sigma_xy < 0 or sigma_yaw < 0:
            raise ValueError("pose noise must be non-negative")
        self.sigma_xy = sigma_xy
        self.sigma_yaw = sigma_yaw
        self.rng = np.random.default_rng(seed)
        self._pose = RobotState(0.0, 0.0, 0.0)
        self.bias_x = 0.0
        self.bias_y = 0.0
        self.bias_yaw = 0.0

    def reset(self, start: RobotState) -> RobotState:
        self._pose = start
        self.bias_x = float(self.rng.normal(0.0, self.sigma_xy)) if self.sigma_xy > 0 else 0.0
        self.bias_y = float(self.rng.normal(0.0, self.sigma_xy)) if self.sigma_xy > 0 else 0.0
        self.bias_yaw = float(self.rng.normal(0.0, self.sigma_yaw)) if self.sigma_yaw > 0 else 0.0
        return self._apply(start)

    def inform_true(self, true_pose: RobotState) -> None:
        self._pose = true_pose

    def step(self, action: np.ndarray, ranges: np.ndarray, dt: float) -> RobotState:
        return self._apply(self._pose)

    def _apply(self, pose: RobotState) -> RobotState:
        return RobotState(
            pose.x + self.bias_x,
            pose.y + self.bias_y,
            math.atan2(math.sin(pose.yaw + self.bias_yaw), math.cos(pose.yaw + self.bias_yaw)),
        )


class NoisyPoseSource(PoseSource):
    """True pose plus independent Gaussian noise. Used only for the sensitivity gate."""

    uses_true_pose = True

    def __init__(self, sigma_xy: float, sigma_yaw: float, seed: int) -> None:
        if sigma_xy < 0 or sigma_yaw < 0:
            raise ValueError("pose noise must be non-negative")
        self.sigma_xy = sigma_xy
        self.sigma_yaw = sigma_yaw
        self.rng = np.random.default_rng(seed)
        self._pose = RobotState(0.0, 0.0, 0.0)

    def reset(self, start: RobotState) -> RobotState:
        self._pose = start
        return self._perturb(start)

    def inform_true(self, true_pose: RobotState) -> None:
        self._pose = true_pose

    def step(self, action: np.ndarray, ranges: np.ndarray, dt: float) -> RobotState:
        return self._perturb(self._pose)

    def _perturb(self, pose: RobotState) -> RobotState:
        if self.sigma_xy == 0 and self.sigma_yaw == 0:
            return pose
        yaw = pose.yaw
        if self.sigma_yaw > 0:
            yaw += float(self.rng.normal(0.0, self.sigma_yaw))
        return RobotState(
            pose.x + float(self.rng.normal(0.0, self.sigma_xy)),
            pose.y + float(self.rng.normal(0.0, self.sigma_xy)),
            math.atan2(math.sin(yaw), math.cos(yaw)),
        )
