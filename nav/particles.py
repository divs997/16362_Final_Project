"""Bootstrap particle filter for a ground robot in the 3D room.

Particles are guesses of ``(x, y, yaw)``. Each update moves them with the
command the policy just chose, plus motion noise. A guess that would enter a
box stays put, because the map is known. Guesses whose predicted ranges match
the measurement are kept. The true pose is never read.
"""

from __future__ import annotations

import math

import numpy as np

from nav.pose import PoseSource
from nav.robot import RobotState
from nav.sensor3d import RangeSensor3D


class ParticleFilter:
    """Predict, weight, and resample. ``estimate`` is the weighted mean pose."""

    def __init__(
        self,
        sensor: RangeSensor3D,
        n_particles: int,
        *,
        seed: int,
        sigma_v: float = 0.05,
        sigma_omega: float = 0.05,
        init_sigma_xy: float = 0.30,
        init_sigma_yaw: float = 0.10,
        radius: float = 0.2,
        body_height: float = 0.45,
        likelihood: str = "sum",
    ) -> None:
        if n_particles < 1:
            raise ValueError("n_particles must be positive")
        if sigma_v < 0 or sigma_omega < 0 or init_sigma_xy < 0 or init_sigma_yaw < 0:
            raise ValueError("noise must be non-negative")
        if likelihood not in ("sum", "mean"):
            raise ValueError("likelihood must be 'sum' or 'mean'")
        self.likelihood = likelihood
        self.sensor = sensor
        self.n_particles = int(n_particles)
        self.sigma_v = float(sigma_v)
        self.sigma_omega = float(sigma_omega)
        self.init_sigma_xy = float(init_sigma_xy)
        self.init_sigma_yaw = float(init_sigma_yaw)
        self.radius = float(radius)
        self.body_height = float(body_height)
        self.rng = np.random.default_rng(seed)
        self.particles = np.zeros((self.n_particles, 3), dtype=np.float64)
        self.weights = np.full(self.n_particles, 1.0 / self.n_particles)
        self.n_eff = float(self.n_particles)

    def reset(self, start: RobotState) -> RobotState:
        """Scatter particles around the approximate start and give them equal weight."""
        if self.sensor.scene.collides(start.x, start.y, self.radius, self.body_height):
            raise ValueError("start pose is in collision")
        xs, ys, yaws = self._scatter(start)
        self.particles[:, 0] = xs
        self.particles[:, 1] = ys
        self.particles[:, 2] = yaws
        self.weights[:] = 1.0 / self.n_particles
        self.n_eff = float(self.n_particles)
        return self.estimate()

    def step(self, action: np.ndarray, ranges: np.ndarray, dt: float) -> RobotState:
        """Motion update, then sensor weighting, then resampling."""
        measured = np.asarray(ranges, dtype=np.float64)
        if measured.shape != (self.sensor.n_beams,):
            raise ValueError(f"expected {self.sensor.n_beams} ranges, got {measured.shape}")
        self._predict(float(action[0]), float(action[1]), dt)
        self._weight(measured)
        self._resample()
        return self.estimate()

    def estimate(self) -> RobotState:
        """Weighted mean of position and circular mean of heading."""
        x = float(np.sum(self.weights * self.particles[:, 0]))
        y = float(np.sum(self.weights * self.particles[:, 1]))
        yaw = math.atan2(
            float(np.sum(self.weights * np.sin(self.particles[:, 2]))),
            float(np.sum(self.weights * np.cos(self.particles[:, 2]))),
        )
        return RobotState(x, y, yaw)

    def _scatter(self, start: RobotState) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs = np.empty(self.n_particles)
        ys = np.empty(self.n_particles)
        yaws = np.empty(self.n_particles)
        scene = self.sensor.scene
        for i in range(self.n_particles):
            x, y, yaw = start.x, start.y, start.yaw
            for _ in range(50):
                x = start.x + float(self.rng.normal(0.0, self.init_sigma_xy))
                y = start.y + float(self.rng.normal(0.0, self.init_sigma_xy))
                yaw = start.yaw + float(self.rng.normal(0.0, self.init_sigma_yaw))
                if not scene.collides(x, y, self.radius, self.body_height):
                    break
            xs[i] = x
            ys[i] = y
            yaws[i] = math.atan2(math.sin(yaw), math.cos(yaw))
        return xs, ys, yaws

    def _predict(self, v: float, omega: float, dt: float) -> None:
        noisy_v = np.full(self.n_particles, v)
        noisy_omega = np.full(self.n_particles, omega)
        if self.sigma_v > 0:
            noisy_v = noisy_v + self.rng.normal(0.0, self.sigma_v, size=self.n_particles)
        if self.sigma_omega > 0:
            noisy_omega = noisy_omega + self.rng.normal(0.0, self.sigma_omega, size=self.n_particles)
        x, y, yaw = _propagate_many(
            self.particles[:, 0],
            self.particles[:, 1],
            self.particles[:, 2],
            noisy_v,
            noisy_omega,
            dt,
        )
        scene = self.sensor.scene
        for i in range(self.n_particles):
            if scene.collides(float(x[i]), float(y[i]), self.radius, self.body_height):
                continue
            self.particles[i, 0] = x[i]
            self.particles[i, 1] = y[i]
            self.particles[i, 2] = yaw[i]

    def _weight(self, measured: np.ndarray) -> None:
        predicted = self.sensor.scan(self.particles[:, 0], self.particles[:, 1], self.particles[:, 2])
        sigma = max(self.sensor.sigma, 1e-6)
        residual = predicted - measured
        squared = np.sum(residual * residual, axis=1)
        if self.likelihood == "mean":
            squared = squared / float(measured.shape[0])
        log_w = -0.5 * squared / (sigma * sigma)
        log_w -= np.max(log_w)
        weights = np.exp(log_w)
        total = float(np.sum(weights))
        if total == 0.0 or not np.isfinite(total):
            self.weights[:] = 1.0 / self.n_particles
        else:
            self.weights = weights / total
        self.n_eff = float(1.0 / np.sum(self.weights * self.weights))

    def _resample(self) -> None:
        positions = (np.arange(self.n_particles) + self.rng.random()) / self.n_particles
        indexes = np.searchsorted(np.cumsum(self.weights), positions)
        indexes = np.clip(indexes, 0, self.n_particles - 1)
        self.particles = self.particles[indexes].copy()
        self.weights[:] = 1.0 / self.n_particles


class ParticleFilterSource(PoseSource):
    """Pose source Divya's environment can call. It ignores the true pose."""

    uses_true_pose = False

    def __init__(self, particle_filter: ParticleFilter) -> None:
        self.filter = particle_filter

    def reset(self, start: RobotState) -> RobotState:
        return self.filter.reset(start)

    def step(self, action: np.ndarray, ranges: np.ndarray, dt: float) -> RobotState:
        return self.filter.step(action, ranges, dt)

    def inform_true(self, true_pose: RobotState) -> None:
        """The simulator may offer the truth. This source does not use it."""


def _propagate_many(
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    v: np.ndarray,
    omega: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same constant-curvature step as ``nav.robot.propagate``, for a batch."""
    if dt < 0:
        raise ValueError("dt must be non-negative")
    straight = np.abs(omega) < 1e-8
    yaw_new = yaw + omega * dt
    omega_safe = np.where(straight, 1.0, omega)
    x_arc = x + (v / omega_safe) * (np.sin(yaw_new) - np.sin(yaw))
    y_arc = y + (v / omega_safe) * (np.cos(yaw) - np.cos(yaw_new))
    x_straight = x + v * np.cos(yaw) * dt
    y_straight = y + v * np.sin(yaw) * dt
    x_out = np.where(straight, x_straight, x_arc)
    y_out = np.where(straight, y_straight, y_arc)
    yaw_out = np.where(straight, yaw, yaw_new)
    return x_out, y_out, np.arctan2(np.sin(yaw_out), np.cos(yaw_out))
