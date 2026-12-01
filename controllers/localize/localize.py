"""Play the named 3D drives inside the Webots room.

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

from nav.drives import DRIVES, run_drive
from nav.robot import RobotState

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
    request = Path(__file__).with_name("record.txt")
    if request.exists():
        name = request.read_text(encoding="utf-8").strip() or "bar"
        request.unlink()
        _record_movie(supervisor, timestep, odom, handles, name)
        return
    frames = _record()
    cursor = 0
    while supervisor.step(timestep) != -1:
        _show(supervisor, odom, handles, frames[cursor % len(frames)])
        cursor += 1


def _record() -> list[dict]:
    frames = []
    for drive in DRIVES.values():
        print(drive.description, flush=True)
        trace = run_drive(drive)
        for index, true in enumerate(trace.true):
            frames.append(_frame(true, trace.estimate[index], trace.dead[index], trace.particles[index]))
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


def _record_movie(supervisor: Supervisor, timestep: int, odom, handles, name: str) -> None:
    """Save one drive as an mp4, then quit. Normal playback is unchanged."""
    drive = DRIVES.get(name, DRIVES["bar"])
    print(f"recording {drive.name}: {drive.description}", flush=True)
    trace = run_drive(drive)
    frames = [
        _frame(true, trace.estimate[index], trace.dead[index], trace.particles[index])
        for index, true in enumerate(trace.true)
    ]
    out = ROOT / "outputs" / f"webots_{drive.name}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    supervisor.simulationSetMode(2)
    supervisor.setLabel(
        0,
        "Green: real robot    Orange: odometry    Blue: particle guesses",
        0.02,
        0.02,
        0.08,
        0x1A1A1A,
        0.0,
        "Arial",
    )
    supervisor.setLabel(1, drive.description, 0.02, 0.09, 0.07, 0x1A1A1A, 0.0, "Arial")
    _show(supervisor, odom, handles, frames[0])
    supervisor.movieStartRecording(str(out), 1280, 720, 0, 100, 1, False)
    if not _hold(supervisor, timestep, 15):
        return
    for frame in frames:
        _show(supervisor, odom, handles, frame)
        if supervisor.step(timestep) == -1:
            return
    if not _hold(supervisor, timestep, 20):
        return
    supervisor.movieStopRecording()
    while not supervisor.movieIsReady():
        if supervisor.step(timestep) == -1:
            return
    print(f"saved {out} failed={supervisor.movieFailed()}", flush=True)
    supervisor.simulationQuit(0)


def _hold(supervisor: Supervisor, timestep: int, steps: int) -> bool:
    for _ in range(steps):
        if supervisor.step(timestep) == -1:
            return False
    return True


def _show(supervisor: Supervisor, odom, handles, frame: dict) -> None:
    _place(supervisor.getSelf(), frame["true"], BODY_Y)
    _place(odom, frame["dead"], BODY_Y)
    shown = _shown_guesses(frame["particles"], SHOWN)
    for index, handle in enumerate(handles):
        if handle is None:
            continue
        height = 0.15 + (index % 5) * 0.08
        handle.getField("translation").setSFVec3f([float(shown[index, 0]), float(shown[index, 1]), height])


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
