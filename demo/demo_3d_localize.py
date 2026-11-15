"""Drive through the 3D room into the full-height bar and compare pose estimates to the truth.

The true robot follows the command unless a box stops it. Odometry only adds
up the command, with noise. The particle filter adds up the same command, then
corrects the guesses with the noisy range scan.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nav.particles import ParticleFilter
from nav.pose import OdometrySource
from nav.robot import RobotState
from nav.scene3d import experiment_room
from nav.sensor3d import RangeSensor3D


def main() -> None:
    scene = experiment_room()
    sensor = RangeSensor3D(scene, sigma=0.05, seed=1)
    particle_filter = ParticleFilter(sensor, n_particles=300, seed=2)
    odometry = OdometrySource(seed=3)
    start = RobotState(1.5, 3.0, 0.0)
    true = start
    particle_filter.reset(start)
    odometry.reset(start)
    action = np.array([0.5, 0.0], dtype=np.float64)
    dt = 0.1
    pf_error = []
    odom_error = []
    update_s = []
    collisions = 0
    for _ in range(120):
        true, hit = scene.drive(true, float(action[0]), float(action[1]), dt, radius=0.2, body_height=0.45)
        collisions += int(hit)
        ranges = sensor.measure(true.x, true.y, true.yaw)
        started = time.perf_counter()
        estimate = particle_filter.step(action, ranges, dt)
        update_s.append(time.perf_counter() - started)
        dead = odometry.step(action, ranges, dt)
        pf_error.append(math.hypot(estimate.x - true.x, estimate.y - true.y))
        odom_error.append(math.hypot(dead.x - true.x, dead.y - true.y))
    print(f"room {scene.width:.0f} x {scene.depth:.0f} x {scene.height:.1f} m, goal {scene.goal}")
    print(f"beams {sensor.n_beams} ({sensor.n_azimuth} azimuths x {len(sensor.elevations)} elevations)")
    print(f"particles {particle_filter.n_particles}, sensor sigma {sensor.sigma:.2f} m")
    print(f"mean position error  particle filter {np.mean(pf_error):.3f} m   odometry {np.mean(odom_error):.3f} m")
    print(f"final position error particle filter {pf_error[-1]:.3f} m   odometry {odom_error[-1]:.3f} m")
    print(f"mean filter update {np.mean(update_s) * 1e3:.1f} ms   wall contacts {collisions}")


if __name__ == "__main__":
    main()
