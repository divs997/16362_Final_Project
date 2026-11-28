# Localization grid

Same 30 trips for every cell (`data/trials_confirm.json`).
Each policy is frozen. A cell changes only the pose source, the particle count, or the laser noise.

Sensor noise levels are 0.02 m, 0.05 m, and 0.10 m.
0.05 m is the noise used while these policies were trained.
The original plan named a noise sweep and did not list the levels, so these three were used.
Motion noise on odometry and on the filter stays at 0.05.
The filter scores beams with the sum likelihood.

## Metric key

| Metric | How it is combined | Which way is better |
| --- | --- | --- |
| Success rate | Trips that reached the goal, divided by 30 | Higher |
| Localization error | Root-mean-square position miss along each trip, then the average of those trip scores, in meters. A large miss counts more than a small one | Lower |
| Obstacle clearance | Closest the body came to an obstacle on that trip, then the average of those closest approaches, in meters | Higher, because farther from obstacles is better |
| Travel time | Median duration of the trips that reached the goal, in seconds. Crashes and timeouts are left out. A step is 0.1 s | Lower |
| Filter update time | Average time of one pose update, in milliseconds. For the particle rows this is the filter. For ground truth and odometry it is that pose source, which does much less work | Lower |

## laser1m

| Laser noise | Pose | Particles | Success rate | Localization error | Obstacle clearance | Travel time | Update time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.02 m | ground truth | — | 29/30 (97%) | 0.000 m | 0.206 m | 8.4 s | 0.00 ms |
| 0.02 m | odometry | — | 29/30 (97%) | 0.074 m | 0.204 m | 8.4 s | 0.01 ms |
| 0.02 m | particles | 20 | 26/30 (87%) | 0.217 m | 0.202 m | 8.7 s | 1.51 ms |
| 0.02 m | particles | 50 | 27/30 (90%) | 0.231 m | 0.202 m | 8.4 s | 3.42 ms |
| 0.02 m | particles | 100 | 27/30 (90%) | 0.201 m | 0.202 m | 8.4 s | 6.70 ms |
| 0.02 m | particles | 250 | 28/30 (93%) | 0.086 m | 0.206 m | 8.5 s | 21.14 ms |
| 0.02 m | particles | 500 | 29/30 (97%) | 0.021 m | 0.205 m | 8.4 s | 43.93 ms |
| 0.05 m | ground truth | — | 29/30 (97%) | 0.000 m | 0.201 m | 8.4 s | 0.00 ms |
| 0.05 m | odometry | — | 29/30 (97%) | 0.074 m | 0.200 m | 8.4 s | 0.01 ms |
| 0.05 m | particles | 20 | 26/30 (87%) | 0.249 m | 0.205 m | 8.7 s | 1.50 ms |
| 0.05 m | particles | 50 | 27/30 (90%) | 0.230 m | 0.203 m | 8.4 s | 3.45 ms |
| 0.05 m | particles | 100 | 28/30 (93%) | 0.146 m | 0.202 m | 8.5 s | 6.87 ms |
| 0.05 m | particles | 250 | 29/30 (97%) | 0.026 m | 0.203 m | 8.4 s | 23.93 ms |
| 0.05 m | particles | 500 | 29/30 (97%) | 0.020 m | 0.200 m | 8.4 s | 45.47 ms |
| 0.10 m | ground truth | — | 29/30 (97%) | 0.000 m | 0.205 m | 8.4 s | 0.00 ms |
| 0.10 m | odometry | — | 29/30 (97%) | 0.074 m | 0.204 m | 8.4 s | 0.01 ms |
| 0.10 m | particles | 20 | 28/30 (93%) | 0.246 m | 0.211 m | 8.9 s | 1.46 ms |
| 0.10 m | particles | 50 | 28/30 (93%) | 0.111 m | 0.202 m | 8.3 s | 3.45 ms |
| 0.10 m | particles | 100 | 29/30 (97%) | 0.033 m | 0.204 m | 8.4 s | 15.13 ms |
| 0.10 m | particles | 250 | 30/30 (100%) | 0.025 m | 0.201 m | 8.5 s | 56.85 ms |
| 0.10 m | particles | 500 | 29/30 (97%) | 0.021 m | 0.202 m | 8.4 s | 115.61 ms |

## laser2m

| Laser noise | Pose | Particles | Success rate | Localization error | Obstacle clearance | Travel time | Update time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.02 m | ground truth | — | 29/30 (97%) | 0.000 m | 0.226 m | 8.3 s | 0.00 ms |
| 0.02 m | odometry | — | 29/30 (97%) | 0.073 m | 0.231 m | 8.4 s | 0.04 ms |
| 0.02 m | particles | 20 | 27/30 (90%) | 0.226 m | 0.227 m | 8.2 s | 4.85 ms |
| 0.02 m | particles | 50 | 28/30 (93%) | 0.126 m | 0.222 m | 8.2 s | 10.54 ms |
| 0.02 m | particles | 100 | 28/30 (93%) | 0.110 m | 0.223 m | 8.3 s | 9.98 ms |
| 0.02 m | particles | 250 | 29/30 (97%) | 0.027 m | 0.228 m | 8.3 s | 45.83 ms |
| 0.02 m | particles | 500 | 29/30 (97%) | 0.020 m | 0.225 m | 8.3 s | 88.28 ms |
| 0.05 m | ground truth | — | 29/30 (97%) | 0.000 m | 0.227 m | 8.3 s | 0.00 ms |
| 0.05 m | odometry | — | 29/30 (97%) | 0.076 m | 0.232 m | 8.4 s | 0.01 ms |
| 0.05 m | particles | 20 | 27/30 (90%) | 0.222 m | 0.228 m | 8.2 s | 1.50 ms |
| 0.05 m | particles | 50 | 28/30 (93%) | 0.127 m | 0.225 m | 8.2 s | 9.74 ms |
| 0.05 m | particles | 100 | 29/30 (97%) | 0.033 m | 0.226 m | 8.4 s | 13.48 ms |
| 0.05 m | particles | 250 | 29/30 (97%) | 0.025 m | 0.226 m | 8.3 s | 38.47 ms |
| 0.05 m | particles | 500 | 29/30 (97%) | 0.017 m | 0.226 m | 8.3 s | 118.37 ms |
| 0.10 m | ground truth | — | 29/30 (97%) | 0.000 m | 0.228 m | 8.4 s | 0.01 ms |
| 0.10 m | odometry | — | 28/30 (93%) | 0.077 m | 0.232 m | 8.3 s | 0.04 ms |
| 0.10 m | particles | 20 | 29/30 (97%) | 0.080 m | 0.229 m | 8.4 s | 5.12 ms |
| 0.10 m | particles | 50 | 29/30 (97%) | 0.043 m | 0.226 m | 8.4 s | 11.25 ms |
| 0.10 m | particles | 100 | 29/30 (97%) | 0.035 m | 0.226 m | 8.4 s | 19.98 ms |
| 0.10 m | particles | 250 | 29/30 (97%) | 0.023 m | 0.226 m | 8.4 s | 22.76 ms |
| 0.10 m | particles | 500 | 29/30 (97%) | 0.020 m | 0.229 m | 8.4 s | 51.18 ms |

## laser3m

| Laser noise | Pose | Particles | Success rate | Localization error | Obstacle clearance | Travel time | Update time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.02 m | ground truth | — | 26/30 (87%) | 0.000 m | 0.241 m | 8.6 s | 0.00 ms |
| 0.02 m | odometry | — | 26/30 (87%) | 0.078 m | 0.241 m | 8.7 s | 0.02 ms |
| 0.02 m | particles | 20 | 25/30 (83%) | 0.073 m | 0.238 m | 8.6 s | 2.69 ms |
| 0.02 m | particles | 50 | 25/30 (83%) | 0.125 m | 0.239 m | 8.4 s | 6.00 ms |
| 0.02 m | particles | 100 | 26/30 (87%) | 0.038 m | 0.239 m | 8.5 s | 11.84 ms |
| 0.02 m | particles | 250 | 26/30 (87%) | 0.032 m | 0.241 m | 8.5 s | 39.03 ms |
| 0.02 m | particles | 500 | 26/30 (87%) | 0.022 m | 0.242 m | 8.6 s | 97.52 ms |
| 0.05 m | ground truth | — | 26/30 (87%) | 0.000 m | 0.241 m | 8.6 s | 0.00 ms |
| 0.05 m | odometry | — | 26/30 (87%) | 0.076 m | 0.239 m | 8.6 s | 0.01 ms |
| 0.05 m | particles | 20 | 26/30 (87%) | 0.073 m | 0.244 m | 8.5 s | 1.54 ms |
| 0.05 m | particles | 50 | 25/30 (83%) | 0.123 m | 0.240 m | 8.4 s | 3.48 ms |
| 0.05 m | particles | 100 | 26/30 (87%) | 0.035 m | 0.238 m | 8.5 s | 6.80 ms |
| 0.05 m | particles | 250 | 26/30 (87%) | 0.028 m | 0.243 m | 8.5 s | 21.52 ms |
| 0.05 m | particles | 500 | 26/30 (87%) | 0.018 m | 0.241 m | 8.6 s | 185.44 ms |
| 0.10 m | ground truth | — | 26/30 (87%) | 0.000 m | 0.244 m | 8.5 s | 0.00 ms |
| 0.10 m | odometry | — | 26/30 (87%) | 0.078 m | 0.242 m | 8.7 s | 0.01 ms |
| 0.10 m | particles | 20 | 26/30 (87%) | 0.073 m | 0.247 m | 8.5 s | 1.60 ms |
| 0.10 m | particles | 50 | 25/30 (83%) | 0.123 m | 0.241 m | 8.4 s | 3.61 ms |
| 0.10 m | particles | 100 | 25/30 (83%) | 0.113 m | 0.240 m | 8.4 s | 7.24 ms |
| 0.10 m | particles | 250 | 26/30 (87%) | 0.027 m | 0.241 m | 8.5 s | 24.60 ms |
| 0.10 m | particles | 500 | 26/30 (87%) | 0.018 m | 0.244 m | 8.5 s | 48.00 ms |
