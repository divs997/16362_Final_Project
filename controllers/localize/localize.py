"""Play the demo_3d_localize drive inside the Webots room.

Webots uses Z up, same as the Python room: (x, y, z). The green robot is
real. The orange robot is odometry. Blue spheres are particle guesses.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from controller import Supervisor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nav.particles import ParticleFilter
from nav.pose import OdometrySource
from nav.robot import RobotState
from nav.scene3d import experiment_room
from nav.sensor3d import RangeSensor3D

SHOWN = 80
BODY_Y = 0.16


def main() -> None:
    supervisor = Supervisor()
    timestep = int(supervisor.getBasicTimeStep())
    particles = _create_particles(supervisor, SHOWN)
    if supervisor.step(timestep) == -1:
        return
    handles = [supervisor.getFromDef(f"P{index}") for index in range(SHOWN)]
    odom = supervisor.getFromDef("ODOM")
    frames = _record()
    cursor = 0
    while supervisor.step(timestep) != -1:
        frame = frames[cursor % len(frames)]
        cursor += 1
        _place(supervisor.getSelf(), frame["true"], BODY_Y)
        _place(odom, frame["dead"], BODY_Y)
        shown = _shown_guesses(frame["particles"], SHOWN)
        for index, handle in enumerate(handles):
            if handle is None:
                continue
            height = 0.15 + (index % 5) * 0.08
            handle.getField("translation").setSFVec3f([float(shown[index, 0]), float(shown[index, 1]), height])


def _record() -> list[dict]:
    scene = experiment_room()
    sensor = RangeSensor3D(scene, sigma=0.05, seed=1)
    particle_filter = ParticleFilter(sensor, n_particles=300, seed=2)
    odometry = OdometrySource(seed=3)
    start = RobotState(1.5, 3.0, 0.0)
    true = start
    estimate = particle_filter.reset(start)
    dead = odometry.reset(start)
    action = np.array([0.5, 0.0], dtype=np.float64)
    frames = [_frame(true, estimate, dead, particle_filter.particles)]
    for _ in range(120):
        true, _ = scene.drive(true, 0.5, 0.0, 0.1, radius=0.2, body_height=0.45)
        ranges = sensor.measure(true.x, true.y, true.yaw)
        estimate = particle_filter.step(action, ranges, 0.1)
        dead = odometry.step(action, ranges, 0.1)
        frames.append(_frame(true, estimate, dead, particle_filter.particles))
    return frames


def _frame(true: RobotState, estimate: RobotState, dead: RobotState, particles: np.ndarray) -> dict:
    return {
        "true": true,
        "estimate": estimate,
        "dead": dead,
        "particles": particles.copy(),
    }


def _shown_guesses(particles: np.ndarray, count: int) -> np.ndarray:
    points = particles[:, :2]
    spread = max(float(np.std(points[:, 0])), float(np.std(points[:, 1])))
    if spread < 0.08:
        center = points.mean(axis=0)
        angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
        return np.column_stack((center[0] + 0.28 * np.cos(angles), center[1] + 0.28 * np.sin(angles)))
    indexes = np.linspace(0, len(points) - 1, count).astype(int)
    return points[indexes]


def _place(node, pose: RobotState, height: float) -> None:
    if node is None:
        return
    node.getField("translation").setSFVec3f([pose.x, pose.y, height])
    node.getField("rotation").setSFRotation([0, 0, 1, pose.yaw])


def _create_particles(supervisor: Supervisor, count: int) -> None:
    children = supervisor.getRoot().getField("children")
    for index in range(count):
        children.importMFNodeFromString(-1, _particle_vrml(index))


def _particle_vrml(index: int) -> str:
    return f"""
DEF P{index} Solid {{
  translation 1.5 3 0.3
  children [
    Shape {{
      appearance PBRAppearance {{
        baseColor 0.15 0.35 0.95
        roughness 1
        metalness 0
      }}
      geometry Sphere {{
        radius 0.05
      }}
    }}
  ]
  name "particle {index}"
}}
"""


if __name__ == "__main__":
    main()
