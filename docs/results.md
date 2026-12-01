# Results copied from the metric grid

These rows are copied from `outputs/metric_grid.md`. Every row is the same 30 trips. A blank particle count means that pose source does not use particles. The three tables use 0.05 m of laser noise, the noise the policies were trained with.

| Metric | What it is | Better |
| --- | --- | --- |
| Arrivals | Trips that reached the goal, out of 30 | Higher |
| Location error | Average across the 30 trips of the root-mean-square position miss on that trip, in meters. A large miss counts more than a small one | Lower |
| Update time | Average time of one pose update, in milliseconds | Lower |
| Closest approach | Closest the body came to an obstacle on a trip, then the average of those, in meters. Left out of the tables below. In the full grid it stays between 0.200 m and 0.247 m | Higher. Farther is safer |
| Trip time | Median length of the trips that reached the goal, in seconds. Crashes and timeouts are left out. Left out of the tables below. In the full grid it stays between 8.2 s and 8.9 s | Lower |

## 1 m policy, 0.05 m noise

| Pose | Particles | Arrivals | Location error (m) | Update time (ms) |
| --- | --- | --- | --- | --- |
| True pose |  | 29/30 | 0.000 | 0.00 |
| Odometry |  | 29/30 | 0.074 | 0.01 |
| Particles | 20 | 26/30 | 0.249 | 1.50 |
| Particles | 50 | 27/30 | 0.230 | 3.45 |
| Particles | 100 | 28/30 | 0.146 | 6.87 |
| Particles | 250 | 29/30 | 0.026 | 23.93 |
| Particles | 500 | 29/30 | 0.020 | 45.47 |

## 2 m policy, 0.05 m noise

| Pose | Particles | Arrivals | Location error (m) | Update time (ms) |
| --- | --- | --- | --- | --- |
| True pose |  | 29/30 | 0.000 | 0.00 |
| Odometry |  | 29/30 | 0.076 | 0.01 |
| Particles | 20 | 27/30 | 0.222 | 1.50 |
| Particles | 50 | 28/30 | 0.127 | 9.74 |
| Particles | 100 | 29/30 | 0.033 | 13.48 |
| Particles | 250 | 29/30 | 0.025 | 38.47 |
| Particles | 500 | 29/30 | 0.017 | 118.37 |

## 3 m policy, 0.05 m noise

| Pose | Particles | Arrivals | Location error (m) | Update time (ms) |
| --- | --- | --- | --- | --- |
| True pose |  | 26/30 | 0.000 | 0.00 |
| Odometry |  | 26/30 | 0.076 | 0.01 |
| Particles | 20 | 26/30 | 0.073 | 1.54 |
| Particles | 50 | 25/30 | 0.123 | 3.48 |
| Particles | 100 | 26/30 | 0.035 | 6.80 |
| Particles | 250 | 26/30 | 0.028 | 21.52 |
| Particles | 500 | 26/30 | 0.018 | 185.44 |

## Location error by particle count and laser noise

Each cell is the location error in meters. The noise levels still disagree at 50 and 100 particles. At 500 particles every cell is 0.017 m to 0.022 m.

| Policy | Noise | 20 | 50 | 100 | 250 | 500 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 m | 0.02 m | 0.217 | 0.231 | 0.201 | 0.086 | 0.021 |
| 1 m | 0.05 m | 0.249 | 0.230 | 0.146 | 0.026 | 0.020 |
| 1 m | 0.10 m | 0.246 | 0.111 | 0.033 | 0.025 | 0.021 |
| 2 m | 0.02 m | 0.226 | 0.126 | 0.110 | 0.027 | 0.020 |
| 2 m | 0.05 m | 0.222 | 0.127 | 0.033 | 0.025 | 0.017 |
| 2 m | 0.10 m | 0.080 | 0.043 | 0.035 | 0.023 | 0.020 |
| 3 m | 0.02 m | 0.073 | 0.125 | 0.038 | 0.032 | 0.022 |
| 3 m | 0.05 m | 0.073 | 0.123 | 0.035 | 0.028 | 0.018 |
| 3 m | 0.10 m | 0.073 | 0.123 | 0.113 | 0.027 | 0.018 |

## Enough particles match the true pose

At 0.05 m laser noise, 30 trips:

- Odometry arrives as often as the true pose, 29/30 or 26/30, but the guess is 0.074–0.076 m off.
- 20 particles is worse on the 1 m and 2 m policies: error 0.249 m and 0.222 m, arrivals 26/30 and 27/30.
- 250 particles matches the true-pose arrivals. Error is 0.026 m, 0.025 m, and 0.028 m.
- 500 particles only improves that to 0.020 m, 0.017 m, and 0.018 m.
- The 3 m policy is 26/30 even with the true pose. A better guess does not add arrivals.
- Closest approach stays 0.200–0.247 m. Successful trips stay 8.2–8.9 s.
