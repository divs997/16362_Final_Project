"""Save a top-down playback of the 3D particle filter and odometry.

The scene matches demo/demo_3d_localize.py: the robot drives into the
full-height bar and stops. The gif shows the true robot, the particle cloud,
and the odometry guess.

    .venv\\Scripts\\python.exe demo\\demo_3d_visualize.py

Open outputs/localize.mp4. The Photos app shows the gif as a still image.
outputs/localize_final.png is the last frame.
"""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from PIL import Image

from nav.particles import ParticleFilter
from nav.pose import OdometrySource
from nav.robot import RobotState
from nav.scene3d import Box, Scene3D, experiment_room
from nav.sensor3d import RangeSensor3D


def main() -> None:
    scene = experiment_room()
    frames = _simulate(scene)
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    gif_path = out_dir / "localize.gif"
    png_path = out_dir / "localize_final.png"
    mp4_path = out_dir / "localize.mp4"
    pictures = _write_gif(scene, frames, gif_path, png_path)
    _write_mp4(pictures, mp4_path)
    print(f"wrote {mp4_path}")
    print(f"wrote {gif_path}")
    print(f"wrote {png_path}")


def _simulate(scene: Scene3D) -> list[dict]:
    sensor = RangeSensor3D(scene, sigma=0.05, seed=1)
    particle_filter = ParticleFilter(sensor, n_particles=300, seed=2)
    odometry = OdometrySource(seed=3)
    start = RobotState(1.5, 3.0, 0.0)
    true = start
    estimate = particle_filter.reset(start)
    dead = odometry.reset(start)
    action = np.array([0.5, 0.0], dtype=np.float64)
    frames = [_snapshot(true, estimate, dead, particle_filter.particles, 0.0, 0.0)]
    for _ in range(120):
        true, _ = scene.drive(true, 0.5, 0.0, 0.1, radius=0.2, body_height=0.45)
        ranges = sensor.measure(true.x, true.y, true.yaw)
        estimate = particle_filter.step(action, ranges, 0.1)
        dead = odometry.step(action, ranges, 0.1)
        frames.append(
            _snapshot(
                true,
                estimate,
                dead,
                particle_filter.particles,
                math.hypot(estimate.x - true.x, estimate.y - true.y),
                math.hypot(dead.x - true.x, dead.y - true.y),
            )
        )
    return frames


def _snapshot(
    true: RobotState,
    estimate: RobotState,
    dead: RobotState,
    particles: np.ndarray,
    pf_error: float,
    odom_error: float,
) -> dict:
    return {
        "true": true,
        "estimate": estimate,
        "dead": dead,
        "particles": particles.copy(),
        "pf_error": pf_error,
        "odom_error": odom_error,
    }


def _write_gif(scene: Scene3D, frames: list[dict], gif_path: Path, png_path: Path) -> list[np.ndarray]:
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    images = []
    true_xy = [(frame["true"].x, frame["true"].y) for frame in frames]
    odom_xy = [(frame["dead"].x, frame["dead"].y) for frame in frames]
    step = 2
    for index in range(0, len(frames), step):
        _draw(ax, scene, frames[index], true_xy[: index + 1], odom_xy[: index + 1])
        fig.tight_layout()
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=100)
        buffer.seek(0)
        image = Image.open(buffer).convert("RGB")
        image.load()
        buffer.close()
        images.append(image)
    images[0].save(
        gif_path,
        save_all=True,
        append_images=images[1:],
        duration=160,
        loop=0,
        disposal=2,
    )
    images[-1].save(png_path)
    plt.close(fig)
    return [np.array(image) for image in images]


def _write_mp4(pictures: list[np.ndarray], mp4_path: Path) -> None:
    import imageio.v2 as imageio

    imageio.mimsave(mp4_path, pictures, fps=6, codec="libx264", quality=8, macro_block_size=1)


def _draw(
    ax: plt.Axes,
    scene: Scene3D,
    frame: dict,
    true_xy: list[tuple[float, float]],
    odom_xy: list[tuple[float, float]],
) -> None:
    ax.clear()
    ax.add_patch(Rectangle((0, 0), scene.width, scene.depth, fill=False, lw=1.4, edgecolor="black"))
    for box in scene.obstacles:
        ax.add_patch(_obstacle_patch(box))
        _label_box(ax, box)
    ax.plot([p[0] for p in true_xy], [p[1] for p in true_xy], color="#1b7f3a", lw=2.0, zorder=2)
    ax.plot(
        [p[0] for p in odom_xy],
        [p[1] for p in odom_xy],
        color="#d35400",
        lw=2.0,
        linestyle="--",
        zorder=3,
    )
    true = frame["true"]
    ax.add_patch(_heading_marker(true.x, true.y, true.yaw, "#1b7f3a"))
    drawn = _visible_particles(frame["particles"])
    ax.scatter(
        drawn[:, 0],
        drawn[:, 1],
        s=16,
        c="#1d4ed8",
        alpha=0.85,
        linewidths=0,
        zorder=8,
    )
    ax.plot(
        frame["dead"].x,
        frame["dead"].y,
        "x",
        color="#d35400",
        markersize=11,
        markeredgewidth=2,
        zorder=6,
    )
    ax.annotate(
        "real robot",
        xy=(true.x, true.y),
        xytext=(0.55, 1.15),
        ha="left",
        fontsize=8,
        color="#1b7f3a",
        arrowprops={"arrowstyle": "->", "color": "#1b7f3a"},
    )
    ax.annotate(
        "particle guesses",
        xy=(float(drawn[np.argmin(drawn[:, 0]), 0]), float(drawn[np.argmin(drawn[:, 0]), 1])),
        xytext=(0.55, 2.05),
        ha="left",
        fontsize=8,
        color="#2f6fed",
        arrowprops={"arrowstyle": "->", "color": "#2f6fed"},
    )
    if frame["dead"].x > scene.width * 0.48:
        ax.annotate(
            "odometry thinks\nthe robot is here",
            xy=(frame["dead"].x, frame["dead"].y),
            xytext=(6.3, 4.35),
            ha="center",
            fontsize=8,
            color="#d35400",
            arrowprops={"arrowstyle": "->", "color": "#d35400"},
        )
    ax.set_xlim(-0.4, scene.width + 0.4)
    ax.set_ylim(-0.4, scene.depth + 0.4)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(
        "The real robot stops at the wall. The dashed guess drives through it.\n"
        f"particle filter is {frame['pf_error']:.2f} m off    "
        f"odometry is {frame['odom_error']:.2f} m off"
    )


def _visible_particles(particles: np.ndarray) -> np.ndarray:
    """Spread copies that landed on the same point so each guess is visible."""
    points = particles[:, :2].copy()
    spread = max(float(np.std(points[:, 0])), float(np.std(points[:, 1])))
    if spread >= 0.12:
        return points
    offsets = np.random.default_rng(0).normal(0.0, 0.95, size=points.shape)
    return points + offsets


def _label_box(ax: plt.Axes, box: Box) -> None:
    center_x = (box.xmin + box.xmax) / 2
    center_y = (box.ymin + box.ymax) / 2
    if box.zmin >= 0.5:
        ax.text(center_x, box.ymax + 0.12, "overhead", ha="center", va="bottom", fontsize=8, color="#3d7ea6")
    elif box.zmax <= 0.45:
        ax.text(center_x, center_y, "low box", ha="center", va="center", fontsize=8, color="#8a4b12")
    else:
        ax.text(center_x, center_y, "wall", ha="center", va="center", fontsize=9, color="white")


def _obstacle_patch(box: Box) -> Rectangle:
    width = box.xmax - box.xmin
    height = box.ymax - box.ymin
    if box.zmin >= 0.5:
        return Rectangle(
            (box.xmin, box.ymin),
            width,
            height,
            fill=False,
            linestyle="--",
            linewidth=1.4,
            edgecolor="#3d7ea6",
        )
    if box.zmax <= 0.45:
        return Rectangle(
            (box.xmin, box.ymin),
            width,
            height,
            facecolor="#f4c89a",
            edgecolor="#c47b2b",
            linewidth=1.0,
        )
    return Rectangle(
        (box.xmin, box.ymin),
        width,
        height,
        facecolor="#b0b0b0",
        edgecolor="#333333",
        linewidth=1.0,
    )


def _heading_marker(x: float, y: float, yaw: float, color: str) -> Polygon:
    nose = 0.38
    tail = 0.16
    points = np.array(
        [
            [nose, 0.0],
            [-tail, 0.12],
            [-tail, -0.12],
        ]
    )
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    world = points @ rotation.T
    world[:, 0] += x
    world[:, 1] += y
    return Polygon(world, closed=True, facecolor=color, edgecolor=color, zorder=4)


if __name__ == "__main__":
    main()
