"""Run one named 3D drive and print the particle-filter and odometry errors.

The drives live in nav/drives.py. The same records are what the tests check
and what the Webots playback shows.

    .venv\\Scripts\\python.exe demo\\demo_3d_localize.py
    .venv\\Scripts\\python.exe demo\\demo_3d_localize.py low_box
    .venv\\Scripts\\python.exe demo\\demo_3d_localize.py under_board
    .venv\\Scripts\\python.exe demo\\demo_3d_localize.py curve
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nav.drives import DRIVES, run_drive
from nav.scene3d import experiment_room


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "bar"
    if name not in DRIVES:
        known = ", ".join(DRIVES)
        raise SystemExit(f"unknown drive {name!r}. Choose one of: {known}")
    scene = experiment_room()
    started = time.perf_counter()
    trace = run_drive(DRIVES[name], scene)
    elapsed = time.perf_counter() - started
    print(trace.drive.description)
    print(f"room {scene.width:.0f} x {scene.depth:.0f} x {scene.height:.1f} m, goal {scene.goal}")
    print(f"drive {name}: {trace.drive.steps} steps from ({trace.drive.start.x:.1f}, {trace.drive.start.y:.1f})")
    print(f"mean position error  particle filter {np.mean(trace.pf_error):.3f} m   odometry {np.mean(trace.odom_error):.3f} m")
    print(f"final position error particle filter {trace.pf_error[-1]:.3f} m   odometry {trace.odom_error[-1]:.3f} m")
    print(f"wall contacts {sum(trace.hits)}   rollout {elapsed:.1f} s")


if __name__ == "__main__":
    main()
