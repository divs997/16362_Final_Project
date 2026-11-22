import math
import unittest

import numpy as np

from nav.env import NavEnv, build_bearing_observation
from nav.robot import RobotState
from nav.scene3d import experiment_room


class NavEnv3DTest(unittest.TestCase):
    def setUp(self) -> None:
        self.env = NavEnv(scene=experiment_room(), sensor_sigma=0.0)

    def test_observation_is_the_goal_arrow_and_the_scan(self) -> None:
        observation, _ = self.env.reset(
            options={"start": RobotState(1.0, 6.5, 0.0), "goal": (8.0, 6.5), "sensor_seed": 1}
        )
        self.assertEqual(observation.shape, (51,))
        self.assertEqual(self.env.observation_space.shape, (51,))
        diagonal = math.hypot(10.0, 8.0)
        self.assertAlmostEqual(float(observation[0]), 7.0 / diagonal)
        self.assertAlmostEqual(float(observation[1]), 1.0, places=5)
        self.assertAlmostEqual(float(observation[2]), 0.0, places=5)
        ranges = self.env.sensor.scan(1.0, 6.5, 0.0)
        np.testing.assert_allclose(observation[3:], np.asarray(ranges) / 6.0, atol=1e-6)
        self.assertTrue(np.all(observation[3:] >= 0.0))
        self.assertTrue(np.all(observation[3:] <= 1.0))

    def test_a_wrong_pose_moves_the_arrow_and_leaves_the_scan(self) -> None:
        ranges = np.full(48, 2.0, dtype=np.float32)
        true = build_bearing_observation(
            RobotState(1.0, 6.5, 0.0), 8.0, 6.5, ranges, 10.0, 8.0, 6.0
        )
        wrong = build_bearing_observation(
            RobotState(4.0, 2.0, 1.0), 8.0, 6.5, ranges, 10.0, 8.0, 6.0
        )
        turned = build_bearing_observation(
            RobotState(1.0, 6.5, math.pi / 2), 8.0, 6.5, ranges, 10.0, 8.0, 6.0
        )
        np.testing.assert_allclose(true[3:], wrong[3:])
        self.assertFalse(np.allclose(true[:3], wrong[:3]))
        self.assertAlmostEqual(float(turned[1]), 0.0, places=5)
        self.assertAlmostEqual(float(turned[2]), -1.0, places=5)

    def test_the_body_drives_under_the_board(self) -> None:
        self.env.reset(
            options={"start": RobotState(2.0, 5.5, 0.0), "goal": (8.0, 6.5), "sensor_seed": 1}
        )
        _, _, terminated, _, info = self.env.step(np.array([0.8, 0.0], dtype=np.float32))
        self.assertFalse(info["collided"])
        self.assertFalse(terminated)
        self.assertGreater(info["true_pose"][0], 2.0)

    def test_the_body_stops_on_the_low_box(self) -> None:
        start = RobotState(6.95, 1.8, 0.0)
        self.env.reset(options={"start": start, "goal": (8.0, 6.5), "sensor_seed": 1})
        _, reward, terminated, _, info = self.env.step(np.array([0.8, 0.0], dtype=np.float32))
        self.assertTrue(info["collided"])
        self.assertTrue(terminated)
        self.assertAlmostEqual(info["true_pose"][0], start.x)
        self.assertAlmostEqual(reward, -self.env.step_cost - self.env.collision_penalty)

    def test_the_same_sensor_seed_repeats_the_scan(self) -> None:
        options = {"start": RobotState(1.0, 6.5, 0.0), "goal": (8.0, 6.5), "sensor_seed": 7}
        noisy = NavEnv(scene=experiment_room(), sensor_sigma=0.05)
        first, _ = noisy.reset(options=options)
        second, _ = noisy.reset(options=options)
        np.testing.assert_allclose(first, second)


if __name__ == "__main__":
    unittest.main()
