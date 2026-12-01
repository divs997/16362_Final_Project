# What the metrics say

More particles make the location guess as good as the truth. They do not make the trip shorter or safer.

Every cell is the same 30 trips from `data/trials_confirm.json`. The driver is one of three frozen policies. A policy can see 1 m, 2 m, or 3 m ahead. Each trip is scored with the true position, with odometry, or with the particle filter. The filter is tried with 20, 50, 100, 250, and 500 particles. The laser noise is 0.02 m, 0.05 m, or 0.10 m. The table below uses 0.05 m, which is the noise used while the policies were trained. The quieter and noisier runs tell the same story. Every cell is in `outputs/metric_grid.md`.

## What each number means

| Metric | How it is combined | Better |
| --- | --- | --- |
| Arrivals | Trips that reached the goal, out of 30 | Higher |
| Location error | Root-mean-square miss along each trip, then the average of those trip scores. A large miss counts more than a small one | Lower |
| Closest approach | Closest the body came to an obstacle on that trip, then the average of those closest approaches | Higher. Farther from obstacles is safer |
| Trip time | Median length of the trips that reached the goal. Crashes and timeouts are left out. One step is 0.1 s | Lower |
| Update time | Average time of one location update. For the filter rows this is the particle filter | Lower |

The true-pose error is 0 m because that guess is the robot's real position.

## Arrivals and location error at 0.05 m noise

| Pose | Arrivals | Location error |
| --- | --- | --- |
| True pose | 29/30 for the 1 m and 2 m policies. 26/30 for the 3 m policy | 0 m |
| Odometry | Same arrivals as the true pose | about 0.07 m |
| 20 particles | 26/30 or 27/30 on the 1 m and 2 m policies | about 0.22 m |
| 250 to 500 particles | Matches the true pose | about 0.02 m |

Twenty particles is a worse guess than odometry, and the short-laser policies arrive less often. A few hundred particles brings the guess to about 2 cm and the arrivals back in line with the true pose.

## What stayed flat

The closest approach stays about 0.20 m to 0.24 m. Successful trips take about 8.4 s. One filter update grows from about 2 ms at 20 particles to tens of milliseconds at 500.

The 3 m policy misses 4 trips even when it is given the true position. A better filter does not recover those misses.
