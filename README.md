# 16-362: Localization and Learned Autonomous Navigation

Divya Gupta (`divs997`) and Daphne Davila (`daphnedavila`).

Private course project. It builds on the 16-362 assignment code, so this repository stays private.

## Question

How does particle count change localization accuracy, and how does that accuracy change the navigation performance of one fixed policy?

## Split

Divya owns the 2D testbed and the navigation policy. Daphne owns the 3D room, the 3D range sensor, and the particle filter. The policy is trained once with the true pose and then frozen. Later experiments only swap where the pose comes from.

| Piece | Owner |
| --- | --- |
| 2D occupancy grid, 2D range sensor, kinematic step | Divya |
| Gym environment, reward, PPO training | Divya |
| Ground-truth and odometry pose sources | Divya |
| Frozen-policy evaluation script | Divya |
| 3D room and 3D range sensor | Daphne |
| Particle filter and `ParticleFilterSource` | Daphne |
| 3D tests, 3D demos, and Webots playback | Daphne |
| Particle-count and sensor-noise sweeps | Together, after the filter plugs in |

## Daphne's contributions

The 3D room is 10 m by 8 m and 2.5 m tall. It has the same floor plan as the 2D testbed, plus a board the robot can drive under. The sensor casts 48 beams from the true robot. The particle filter returns `(x, y, yaw)` from the commanded motion and those ranges. It does not read the true pose. `ParticleFilterSource` matches the pose interface the policy already uses.

| Piece | File |
| --- | --- |
| 3D room and collision | `nav/scene3d.py` |
| 48-beam range sensor | `nav/sensor3d.py` |
| Particle filter | `nav/particles.py` |
| Checks for the room, sensor, and filter | `3D tests/test_localize.py` |
| Bar-drive errors | `demo/demo_3d_localize.py` |
| Top-down video of that drive | `demo/demo_3d_visualize.py` |
| Webots playback | `worlds/localize.wbt`, `controllers/localize/localize.py` |
| Notes for retraining the policy on this room | `docs/train_3d.md` |

The filter is not connected to the frozen policy yet. Divya retrains on the 3D room using `docs/train_3d.md`, then swaps in `ParticleFilterSource` for the localization runs.

## Pose contract

Every pose source implements the same step: given the action, the range readings, and the timestep, return an estimated `(x, y, yaw)`.

Three sources, one policy:

- ground truth, used for training
- odometry, the weak baseline
- particle filter, Daphne's implementation

The observation is estimated pose, goal pose, and the range readings. The action is forward speed and yaw rate. Range readings stay identical across the three conditions, including the noise seed. Policy weights do not change after training.

## Evaluation

Use the same trained policy, maps, starts, goals, and noise settings. Record localization error, obstacle clearance, success rate, travel time, and time per filter update.

## Setup

```bash
git clone https://github.com/divs997/16362_Final_Project.git
cd 16362_Final_Project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Tests and demos

`2D tests` holds the grid, gym, and trial checks. `3D tests` holds the room, sensor, and particle-filter checks. `demo` holds the matching playbacks: `demo_2d_motion.py` for the grid, and `demo_3d_localize.py` plus `demo_3d_visualize.py` for the bar drive.

```powershell
.venv\Scripts\python.exe -m unittest discover -s "2D tests"
.venv\Scripts\python.exe -m unittest discover -s "3D tests"
.venv\Scripts\python.exe demo\demo_3d_localize.py
.venv\Scripts\python.exe demo\demo_3d_visualize.py
```

How to retrain the frozen policy on this room is in `docs/train_3d.md`.

## 3D demo

The Webots playback of the bar drive is saved in the repo. It is the same room and the same run as `demo/demo_3d_localize.py`: the green robot starts at (1.5, 3.0) and stops at the full-height bar, the orange robot is odometry and drives through the bar, and the blue spheres are the particle guesses.

| File | What it is |
| --- | --- |
| `worlds/localize.wbt` | The 10 m by 8 m room, obstacles, robot, and camera |
| `controllers/localize/localize.py` | Replays that drive when the world is running |
| `controllers/localize/runtime.ini` | Tells Webots to use this project's `.venv` Python |

Open it from the project folder:

```powershell
& "$env:LOCALAPPDATA\Programs\Webots\msys64\mingw64\bin\webots.exe" "worlds\localize.wbt"
```

Or in Webots: File, Open World, and choose `worlds\localize.wbt`. Press the play button if the robots are still. Drag with the left mouse button to turn the view, the right button to slide, and the scroll wheel to zoom. The drive loops.

On this machine the world file is:

`C:\Users\viole\OneDrive\College\Robotics (16-362)\Robotics Final Project (16-362)\16362_Final_Project\worlds\localize.wbt`
