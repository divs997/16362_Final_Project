# 16-362: Localization and Learned Autonomous Navigation

Divya Gupta (`divs997`) and Daphne Davila (`daphnedavila`).

Private course project. It builds on the 16-362 assignment code, so this repository stays private.

## Question

How does particle count change localization accuracy, and how does that accuracy change the navigation performance of one fixed policy?

## Split

Divya owns the navigation policy. Daphne owns the particle filter. The policy is trained once with the true pose and then frozen. Later experiments only swap where the pose comes from.

| Piece | Owner |
| --- | --- |
| Map, kinematic step, shared range sensor | Divya |
| Gym environment, reward, PPO training | Divya |
| Ground-truth and odometry pose sources | Divya |
| Frozen-policy evaluation script | Divya |
| Particle predict, weight, resample | Daphne |
| Particle-count and sensor-noise sweeps | Together, after the filter plugs in |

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
