"""Named drives through the 3D room.

The tests and the 3D demos both call ``run_drive``, so a check and its
playback follow the same start, command, and step count.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nav.particles import ParticleFilter
from nav.pose import OdometrySource
from nav.robot import RobotState
from nav.scene3d import Scene3D, experiment_room
from nav.sensor3d import RangeSensor3D

RADIUS = 0.2
BODY_HEIGHT = 0.45


@dataclass(frozen=True)
class Drive:
    """One constant command, repeated for ``steps`` control cycles."""

    name: str
    start: RobotState
    v: float
    omega: float
    steps: int
    description: str
    n_particles: int = 300
    sensor_seed: int = 1
    filter_seed: int = 2
    odom_seed: int = 3
    init_sigma_xy: float = 0.30
    init_sigma_yaw: float = 0.10
    sigma_v: float = 0.05
    sigma_omega: float = 0.05
    dt: float = 0.1


DRIVES: dict[str, Drive] = {
    "bar": Drive(
        "bar",
        RobotState(1.5, 3.0, 0.0),
        v=0.5,
        omega=0.0,
        steps=120,
        description="The real robot stops at the bar. Odometry drives through it.",
    ),
    "low_box": Drive(
        "low_box",
        RobotState(5.4, 1.8, 0.0),
        v=0.5,
        omega=0.0,
        steps=60,
        description="The real robot stops at the low box. Odometry drives through it.",
    ),
    "under_board": Drive(
        "under_board",
        RobotState(2.5, 1.8, math.pi / 2),
        v=0.4,
        omega=0.0,
        steps=90,
        description="The real robot drives under the hanging board.",
    ),
    "curve": Drive(
        "curve",
        RobotState(1.5, 1.5, 0.4),
        v=0.45,
        omega=0.25,
        steps=80,
        description="The robot turns through the open part of the room.",
        n_particles=200,
        sensor_seed=7,
        filter_seed=8,
        odom_seed=9,
        init_sigma_xy=0.05,
        init_sigma_yaw=0.02,
    ),
}


@dataclass
class DriveTrace:
    """Poses after each step, including the start at index 0."""

    drive: Drive
    true: list[RobotState]
    estimate: list[RobotState]
    dead: list[RobotState]
    particles: list[np.ndarray]
    hits: list[bool]
    pf_error: list[float]
    odom_error: list[float]


def run_drive(drive: Drive, scene: Scene3D | None = None) -> DriveTrace:
    """Roll out one drive with the particle filter and odometry."""
    scene = experiment_room() if scene is None else scene
    sensor = RangeSensor3D(scene, sigma=0.05, seed=drive.sensor_seed)
    particle_filter = ParticleFilter(
        sensor,
        n_particles=drive.n_particles,
        seed=drive.filter_seed,
        sigma_v=drive.sigma_v,
        sigma_omega=drive.sigma_omega,
        init_sigma_xy=drive.init_sigma_xy,
        init_sigma_yaw=drive.init_sigma_yaw,
        radius=RADIUS,
        body_height=BODY_HEIGHT,
    )
    odometry = OdometrySource(seed=drive.odom_seed, sigma_v=drive.sigma_v, sigma_omega=drive.sigma_omega)
    action = np.array([drive.v, drive.omega], dtype=np.float64)
    true = drive.start
    estimate = particle_filter.reset(drive.start)
    dead = odometry.reset(drive.start)
    true_poses = [true]
    estimates = [estimate]
    dead_poses = [dead]
    clouds = [particle_filter.particles.copy()]
    hits: list[bool] = []
    pf_error: list[float] = []
    odom_error: list[float] = []
    for _ in range(drive.steps):
        true, hit = scene.drive(true, drive.v, drive.omega, drive.dt, radius=RADIUS, body_height=BODY_HEIGHT)
        ranges = sensor.measure(true.x, true.y, true.yaw)
        estimate = particle_filter.step(action, ranges, drive.dt)
        dead = odometry.step(action, ranges, drive.dt)
        true_poses.append(true)
        estimates.append(estimate)
        dead_poses.append(dead)
        clouds.append(particle_filter.particles.copy())
        hits.append(hit)
        pf_error.append(math.hypot(estimate.x - true.x, estimate.y - true.y))
        odom_error.append(math.hypot(dead.x - true.x, dead.y - true.y))
    return DriveTrace(drive, true_poses, estimates, dead_poses, clouds, hits, pf_error, odom_error)


def neff_trace(drive: Drive, n_particles: int, likelihood: str = "sum") -> dict[str, float | str | int]:
    """Mean pre-resample effective sample size along one scripted drive.

    The particle clouds are not stored. ``n_eff`` is read after the sensor
    update and before resampling puts the weights back to uniform.
    """
    scene = experiment_room()
    sensor = RangeSensor3D(scene, sigma=0.05, seed=drive.sensor_seed)
    particle_filter = ParticleFilter(
        sensor,
        n_particles=n_particles,
        seed=drive.filter_seed,
        sigma_v=drive.sigma_v,
        sigma_omega=drive.sigma_omega,
        init_sigma_xy=drive.init_sigma_xy,
        init_sigma_yaw=drive.init_sigma_yaw,
        radius=RADIUS,
        body_height=BODY_HEIGHT,
        likelihood=likelihood,
    )
    action = np.array([drive.v, drive.omega], dtype=np.float64)
    true = drive.start
    particle_filter.reset(drive.start)
    values: list[float] = []
    for _ in range(drive.steps):
        true, _hit = scene.drive(
            true, drive.v, drive.omega, drive.dt, radius=RADIUS, body_height=BODY_HEIGHT
        )
        ranges = sensor.measure(true.x, true.y, true.yaw)
        particle_filter.step(action, ranges, drive.dt)
        values.append(float(particle_filter.n_eff))
    return {
        "drive": drive.name,
        "n_particles": int(n_particles),
        "likelihood": likelihood,
        "mean_neff": float(np.mean(values)),
        "min_neff": float(np.min(values)),
    }
