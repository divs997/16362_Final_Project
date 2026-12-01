# 16-362: Localization and Learned Autonomous Navigation

Divya Gupta (`divs997`) and Daphne Davila (`daphnedavila`).

Private course project. It builds on the 16-362 assignment code, so this repository stays private.

## Question

How does particle count change localization accuracy, and how does that accuracy change the navigation performance of one fixed policy?

## Contributions

Divya owns the driver. Daphne owns the room and the location guess. The policies are trained with the true pose and then frozen. Localization runs swap only where the pose comes from.

Divya built the 2D testbed, the gym environment, the reward, and PPO training. She retrained in the 3D room and froze three policies, which see 1 m, 2 m, or 3 m. She added the true-pose and odometry baselines, the trip lists, and the check that a wrong pose makes the driver do worse.

Daphne built the 10 m by 8 m by 2.5 m room, the 48-beam laser, and the particle filter. The filter returns `(x, y, yaw)` from the commanded motion and the laser. It does not read the true pose. She added the 3D checks, the Webots playback, and the particle-count and sensor-noise grid.

| Piece | Where | Who |
| --- | --- | --- |
| Gym environment, reward, and PPO training | `nav/env.py`, `scripts/train_ppo.py` | Divya |
| True pose, odometry, and stuck-error pose | `nav/pose.py` | Divya |
| Trip scoring and the wrong-pose check | `nav/evaluate.py`, `scripts/eval_persistent.py`, `data/trials_confirm.json` | Divya |
| Frozen 1 m, 2 m, and 3 m policies | `models/ppo_3d_laser1m_best.zip`, `models/ppo_3d_laser2m_best.zip`, `models/ppo_3d_laser3m_best.zip` | Divya |
| 3D room and 48-beam laser | `nav/scene3d.py`, `nav/sensor3d.py` | Daphne |
| Particle filter | `nav/particles.py` | Daphne |
| 3D checks, scripted drives, and Webots playback | `3D tests/test_localize.py`, `nav/drives.py`, `worlds/localize.wbt` | Daphne |
| Particle-count and sensor-noise grid | `scripts/eval_grid.py`, `outputs/metric_grid.md` | Daphne |

## Pose contract

Every pose source implements the same step: given the action, the range readings, and the timestep, return an estimated `(x, y, yaw)`.

Three pose sources, used with each frozen policy:

- ground truth, used for training
- odometry, the weak baseline
- particle filter

The 3D policies see the direction to the goal from the location guess, plus a short laser. The action is forward speed and yaw rate. Policy weights do not change after training.

## Evaluation

Every cell uses the same 30 trips in `data/trials_confirm.json`. A cell changes the frozen policy, the pose source, the particle count, or the laser noise. The scored grid is in `outputs/metric_grid.md`. A short reading of those results is in `docs/results.md`.

| Metric | How it is combined | Better |
| --- | --- | --- |
| Success rate | Trips that reached the goal, divided by 30 | Higher |
| Localization error | Root-mean-square position miss along each trip, then the average of those trip scores, in meters. A large miss counts more than a small one | Lower |
| Obstacle clearance | Closest the body came to an obstacle on that trip, then the average of those closest approaches, in meters | Higher. Farther from obstacles is better |
| Travel time | Median duration of the trips that reached the goal, in seconds. Crashes and timeouts are left out. A step is 0.1 s | Lower |
| Filter update time | Average time of one pose update, in milliseconds. For a particle row this is the filter. For ground truth and odometry it is that pose source | Lower |

## Setup

```bash
git clone https://github.com/divs997/16362_Final_Project.git
cd 16362_Final_Project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Tests and demos

`2D tests` holds the grid, gym, and trial checks. `3D tests` holds the room, sensor, and particle-filter checks. `demo` holds the matching playbacks: `demo_2d_motion.py` for the grid, and `demo_3d_localize.py` plus `demo_3d_visualize.py` for the 3D drives `bar`, `low_box`, `under_board`, and `curve`.

```powershell
.venv\Scripts\python.exe -m unittest discover -s "2D tests"
.venv\Scripts\python.exe -m unittest discover -s "3D tests"
.venv\Scripts\python.exe demo\demo_3d_localize.py
.venv\Scripts\python.exe demo\demo_3d_visualize.py
```

How to retrain the frozen policy on this room is in `docs/train_3d.md`.

## 3D demo

The Webots playback loops the four drives in `nav/drives.py`. The green robot is real, the orange robot is odometry, and the blue spheres are the particle guesses. On `bar` and `low_box` the real robot stops and odometry keeps going. On `under_board` the real robot drives under the hanging board.

| File | What it is |
| --- | --- |
| `worlds/localize.wbt` | The 10 m by 8 m room, obstacles, robot, and camera |
| `controllers/localize/localize.py` | Replays the four drives when the world is running |
| `controllers/localize/runtime.ini` | The Python executable Webots uses for that controller |

### Run it on your computer

1. Install [Webots R2025a](https://cyberbotics.com/). On Windows, `winget install Cyberbotics.Webots` works.
2. From the project folder, create the virtual environment and install the packages, as in Setup above. The controller needs `numpy`.
3. Point Webots at that Python. In `controllers/localize/runtime.ini`, set `COMMAND` to your `.venv\Scripts\python.exe`. The file currently contains one machine's path, so replace that whole line. From the project folder, this prints a path without spaces:

```powershell
cmd /c for %I in (".venv\Scripts\python.exe") do @echo %~sI
```

Paste the printed path into `runtime.ini`:

```ini
[python]
COMMAND = C:\path\printed\above\python.exe
OPTIONS = -u
```

4. Open the world and press play if the clock stays at 0. From the project folder:

```powershell
& "$env:LOCALAPPDATA\Programs\Webots\msys64\mingw64\bin\webots.exe" "worlds\localize.wbt"
```

Or in Webots: File, Open World, and choose `worlds\localize.wbt`.

The console lists the four drives, then the robots start moving. That first pause is the controller recording the drives. Drag with the left mouse button to turn the view, the right button to slide, and the scroll wheel to zoom. The four drives then loop.

If the console says the controller failed to start, `COMMAND` is not your Python. Fix that line and reload the world.
