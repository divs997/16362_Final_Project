"""Drive a disk robot through the 2D occupancy grid and save the path."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nav.grid import make_room
from nav.robot import RobotState, move


def main() -> None:
    room = make_room(10.0, 8.0, resolution=0.1, obstacles=[(4.0, 3.0, 6.0, 5.0)])
    radius = 0.2
    dt = 0.1
    state = RobotState(1.5, 1.5, 0.0)
    # Bottom, up the right side, then back across the top, clear of the center box.
    commands = (
        _hold(1.0, 0.0, 7.0, dt)
        + _hold(0.0, math.pi / 2, 1.0, dt)
        + _hold(1.0, 0.0, 5.0, dt)
        + _hold(0.0, math.pi / 2, 1.0, dt)
        + _hold(1.0, 0.0, 7.0, dt)
    )
    xs = [state.x]
    ys = [state.y]
    collisions: list[tuple[float, float]] = []
    for v, omega in commands:
        state, collided = move(state, v, omega, dt=dt, grid=room, radius=radius)
        xs.append(state.x)
        ys.append(state.y)
        if collided:
            collisions.append((state.x, state.y))

    # A command aimed through the center obstacle, to show a blocked step.
    blocked, hit = move(RobotState(2.0, 4.0, 0.0), v=3.0, omega=0.0, dt=1.0, grid=room, radius=radius)

    extent = [
        room.origin_x,
        room.origin_x + room.width * room.resolution,
        room.origin_y,
        room.origin_y + room.height * room.resolution,
    ]
    fig, ax = plt.subplots(figsize=(8, 6.4))
    ax.imshow(room.grid, origin="lower", cmap="gray_r", extent=extent, vmin=0, vmax=1)
    ax.plot(xs, ys, color="#d9480f", linewidth=2, label="path")
    ax.scatter([xs[0]], [ys[0]], c="#1d4e89", s=40, zorder=3, label="start")
    ax.scatter([xs[-1]], [ys[-1]], c="#2b8a3e", s=40, zorder=3, label="end")
    if collisions:
        cx, cy = zip(*collisions)
        ax.scatter(cx, cy, c="#c92a2a", s=18, zorder=4, label="blocked step")
    ax.scatter(
        [blocked.x],
        [blocked.y],
        c="#c92a2a",
        s=40,
        marker="x",
        zorder=4,
        label="rejected step",
    )
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Unicycle in an occupancy grid")
    ax.legend(loc="upper right")
    fig.tight_layout()

    out = Path(__file__).resolve().parents[1] / "outputs" / "motion_demo.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)

    print(f"steps={len(commands)} end=({state.x:.2f}, {state.y:.2f}, yaw={state.yaw:.2f})")
    print(f"blocked_steps={len(collisions)} saved={out}")
    print(
        "center_obstacle_command "
        f"collided={hit} stayed_at=({blocked.x:.2f}, {blocked.y:.2f})"
    )
    path = np.column_stack([xs, ys])
    print(f"path_length_m={_polyline_length(path):.2f}")


def _hold(v: float, omega: float, seconds: float, dt: float) -> list[tuple[float, float]]:
    return [(v, omega)] * int(round(seconds / dt))


def _polyline_length(points: np.ndarray) -> float:
    deltas = np.diff(points, axis=0)
    return float(np.sum(np.linalg.norm(deltas, axis=1)))


if __name__ == "__main__":
    main()
