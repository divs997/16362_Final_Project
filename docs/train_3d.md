# Train the policy on the 3D room

This is for Divya. The 3D room, range sensor, and particle filter are in place. Training still goes through `nav/env.py` and `scripts/train_ppo.py`, which use the 2D occupancy grid and a 16-beam scan. Retrain on the 3D room before freezing the policy. Score the particle filter only after that policy is frozen.

## What stays the same

The robot is still a planar unicycle. The pose is still `(x, y, yaw)`. The action is still forward speed `v` and yaw rate `omega`.

Keep the current reward, episode limits, and PPO settings in `scripts/train_ppo.py`:

| Setting | Value |
| --- | --- |
| `dt` | 0.1 s |
| `v` | 0 to 0.8 m/s |
| `omega` | -1.5 to 1.5 rad/s |
| radius | 0.2 m |
| goal radius | 0.4 m |
| minimum start-goal distance | 4 m |
| max steps | 250 |
| step cost | 0.01 |
| collision penalty | 2 |
| success bonus | 10 |
| sensor noise | 0.05 m |
| max range | 6 m |
| PPO | the loop already in `scripts/train_ppo.py` |

Train with `GroundTruthSource`. The observation's distance and bearing still come from the estimated pose. The range readings still come from the true pose. Reward still uses the true distance to the goal.

Save the new checkpoint under a new filename. `models/ppo_best.zip` is the 2D policy, and its observation has 25 numbers. The 3D observation has 57, so those weights cannot be loaded into the new network.

## What the 3D room adds

`nav.scene3d.experiment_room()` is 10 m by 8 m and 2.5 m tall. The floor plan matches `nav.env.experiment_room`, plus one hanging board.

| Obstacle | Box `(xmin, ymin, zmin, xmax, ymax, zmax)` | What the body does |
| --- | --- | --- |
| Full-height bar | `(4.0, 1.5, 0.0, 4.6, 5.5, 2.5)` | Blocks the robot |
| Low box | `(7.2, 1.2, 0.0, 8.4, 2.4, 0.2)` | Blocks the body. A horizontal beam at sensor height passes over it |
| Hanging board | `(1.5, 4.0, 1.0, 3.5, 7.0, 2.5)` | The body drives under it. An upward beam hits it |

The body used for collision is a cylinder of radius 0.2 m and height 0.45 m. The fixed goal `(8.0, 6.5)` on the scene is for the localization demo. Training should keep sampling starts and goals, and keep rejecting the validation and test trips in `data/trials.json`.

## Sensor

Use `RangeSensor3D` with its defaults so the policy and the particle filter share one beam pattern.

- 16 azimuths, from `-pi` to `pi`, endpoint excluded. Azimuth 0 is forward.
- Elevations `-0.20`, `0.0`, `0.35` radians. Elevation is the outer index, azimuth is the inner index.
- Sensor height `sensor_z = 0.30` m.
- 48 beams. The observation length is `9 + 48 = 57`.

`measure(x, y, yaw)` is the noisy scan from the true robot. Pass that same vector to `pose_source.step`. On each episode, reseed the sensor the way `NavEnv` already reseeds its range noise:

```python
from nav.scene3d import experiment_room
from nav.sensor3d import RangeSensor3D

scene = experiment_room()
sensor = RangeSensor3D(scene, sigma=0.05, seed=0)
sensor.rng = np.random.default_rng(sensor_seed)
ranges = sensor.measure(true.x, true.y, true.yaw).astype(np.float32)
```

## Observation

Build the same nine pose features as `build_observation` in `nav/env.py`. Divide x and the goal x by the room width, 10. Divide y and the goal y by the room depth, 8. The diagonal is `hypot(10, 8)`. Then append `ranges / 6.0`.

```python
import math
import numpy as np
from nav.robot import RobotState

def observe(estimate: RobotState, goal_x: float, goal_y: float, ranges: np.ndarray) -> np.ndarray:
    width, depth, max_range = 10.0, 8.0, 6.0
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
            dist / math.hypot(width, depth),
            math.cos(bearing),
            math.sin(bearing),
        ],
        dtype=np.float32,
    )
    return np.concatenate([features, ranges / np.float32(max_range)])
```

Set the gym observation space to `Box(low=-5, high=5, shape=(57,), dtype=np.float32)`.

## Step and collision

Replace `nav.robot.move` and `grid.in_collision` with the scene. A blocked command leaves the true pose unchanged and returns `hit=True`.

```python
true, hit = scene.drive(
    true, v, omega, dt=0.1, radius=0.2, body_height=0.45
)
free = not scene.collides(x, y, radius=0.2, body_height=0.45)
```

`scripts/train_ppo.py` constructs `NavEnv(forbidden=forbidden)` and trains with `GroundTruthSource` inside that env. Point that constructor at the 3D scene, sensor, and `observe` above. Leave the seed loop, the 80% validation gate, and `run_trials` as they are.

```powershell
.venv\Scripts\python.exe scripts\train_ppo.py --timesteps 400000
```

## Frozen-policy evaluation

After the checkpoint is frozen, swap only the pose source. Keep the 48-beam measurement from the true robot.

```python
from nav.particles import ParticleFilter, ParticleFilterSource
from nav.pose import GroundTruthSource, OdometrySource

# Training and the ceiling condition.
GroundTruthSource()

# Weak baseline. It integrates the command, including a command the wall rejected.
OdometrySource(seed=3)

# Localization condition. This source ignores inform_true.
particle_filter = ParticleFilter(sensor, n_particles=300, seed=2)
ParticleFilterSource(particle_filter)
```

`ParticleFilter.step` requires `ranges.shape == (48,)`. A 16-beam scan from `nav.sensor.scan` will raise. Use one `RangeSensor3D` for the measurement and for the filter, with the same azimuths and elevations. Change `n_particles` and `sigma` only in the evaluation sweep. The trained weights stay fixed.
