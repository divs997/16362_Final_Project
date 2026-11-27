import math
import unittest

import numpy as np
import torch

from nav.env import NavEnv, build_observation, experiment_room
from nav.grid import make_room
from nav.pose import GroundTruthSource, NoisyPoseSource, OdometrySource, PersistentBiasSource
from nav.robot import RobotState
from nav.sensor import scan
from nav.weights import actor_change, select_actor


class ScanTest(unittest.TestCase):
    def test_beam_reaches_the_left_wall(self) -> None:
        room = make_room(6.0, 6.0, resolution=0.25)
        # Facing -x from x=1. Distance to the wall face is 0.75 m.
        ranges = scan(room, 1.0, 3.0, math.pi, n_beams=1, max_range=5.0)
        self.assertEqual(ranges.shape, (1,))
        self.assertAlmostEqual(float(ranges[0]), 0.75, delta=room.resolution)

    def test_short_range_returns_the_cap(self) -> None:
        room = make_room(6.0, 6.0, resolution=0.25)
        ranges = scan(room, 3.0, 1.0, 0.0, n_beams=4, max_range=0.05)
        self.assertTrue(np.allclose(ranges, 0.05))

    def test_full_scan_length(self) -> None:
        room = experiment_room()
        ranges = scan(room, 1.0, 6.5, 0.0, n_beams=16, max_range=6.0)
        self.assertEqual(ranges.shape, (16,))
        self.assertTrue(np.all(ranges > 0.0))
        self.assertTrue(np.all(ranges <= 6.0))


class RoomTest(unittest.TestCase):
    def test_bar_blocks_the_middle_and_leaves_a_gap(self) -> None:
        room = experiment_room()
        self.assertTrue(room.is_occupied(4.3, 3.0))
        self.assertTrue(room.is_occupied(7.6, 1.8))
        self.assertFalse(room.is_occupied(4.3, 6.5))
        self.assertFalse(room.in_collision(1.0, 6.5, 0.2))


class NavEnvTest(unittest.TestCase):
    def setUp(self) -> None:
        self.env = NavEnv(sensor_sigma=0.0)

    def test_reset_is_repeatable(self) -> None:
        first, _ = NavEnv().reset(seed=3)
        second, _ = NavEnv().reset(seed=3)
        np.testing.assert_allclose(first, second)

    def test_forward_motion_is_rewarded(self) -> None:
        self.env.reset(
            seed=0,
            options={"start": RobotState(1.0, 6.5, 0.0), "goal": (5.0, 6.5), "sensor_seed": 1},
        )
        _, reward, terminated, _, info = self.env.step(np.array([0.8, 0.0], dtype=np.float32))
        self.assertGreater(reward, 0.0)
        self.assertFalse(terminated)
        self.assertLess(info["dist"], 4.0)

    def test_standing_still_pays_the_step_cost(self) -> None:
        self.env.reset(
            seed=0,
            options={"start": RobotState(1.0, 6.5, 0.0), "goal": (5.0, 6.5), "sensor_seed": 1},
        )
        _, reward, _, _, info = self.env.step(np.array([0.0, 0.0], dtype=np.float32))
        self.assertAlmostEqual(reward, -self.env.step_cost)
        self.assertFalse(info["collided"])

    def test_driving_into_the_wall_ends_the_episode(self) -> None:
        start = RobotState(0.36, 4.0, math.pi)
        self.env.reset(seed=0, options={"start": start, "goal": (8.0, 4.0), "sensor_seed": 1})
        _, reward, terminated, truncated, info = self.env.step(np.array([0.8, 0.0], dtype=np.float32))
        self.assertTrue(info["collided"])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(reward, -self.env.step_cost - self.env.collision_penalty)
        self.assertAlmostEqual(info["true_pose"][0], start.x)

    def test_reaching_the_goal_ends_the_episode(self) -> None:
        self.env.reset(
            seed=0,
            options={"start": RobotState(1.0, 6.5, 0.0), "goal": (1.45, 6.5), "sensor_seed": 1},
        )
        _, reward, terminated, truncated, info = self.env.step(np.array([0.8, 0.0], dtype=np.float32))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["success"])
        self.assertGreater(reward, self.env.success_bonus - 1.0)

    def test_timeout_is_a_truncation(self) -> None:
        env = NavEnv(max_steps=1, sensor_sigma=0.0)
        env.reset(
            options={"start": RobotState(1.0, 6.5, 0.0), "goal": (5.0, 6.5), "sensor_seed": 1}
        )
        _, _, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertFalse(info["success"])

    def test_bearing_uses_the_estimated_pose(self) -> None:
        room = experiment_room()
        ranges = np.ones(16, dtype=np.float32)
        facing = build_observation(RobotState(1.0, 1.0, 0.0), 4.0, 1.0, ranges, room, 6.0)
        turned = build_observation(RobotState(1.0, 1.0, math.pi / 2), 4.0, 1.0, ranges, room, 6.0)
        self.assertAlmostEqual(float(facing[7]), 1.0, places=5)
        self.assertAlmostEqual(float(facing[8]), 0.0, places=5)
        self.assertAlmostEqual(float(turned[7]), 0.0, places=5)
        self.assertAlmostEqual(float(turned[8]), -1.0, places=5)

    def test_observation_matches_the_pose_and_goal(self) -> None:
        observation, _ = self.env.reset(
            seed=0,
            options={"start": RobotState(1.0, 6.5, 0.0), "goal": (5.0, 6.5), "sensor_seed": 1},
        )
        self.assertEqual(observation.shape, (25,))
        self.assertAlmostEqual(float(observation[0]), 1.0 / 10.0)
        self.assertAlmostEqual(float(observation[1]), 6.5 / 8.0)
        self.assertAlmostEqual(float(observation[2]), 1.0)
        self.assertAlmostEqual(float(observation[4]), 5.0 / 10.0)
        diagonal = math.hypot(10.0, 8.0)
        self.assertAlmostEqual(float(observation[6]), 4.0 / diagonal)
        self.assertAlmostEqual(float(observation[7]), 1.0)
        self.assertTrue(np.all(observation[9:] >= 0.0))
        self.assertTrue(np.all(observation[9:] <= 1.0))


class PoseSourceTest(unittest.TestCase):
    def test_ground_truth_reports_the_informed_pose(self) -> None:
        source = GroundTruthSource()
        source.reset(RobotState(0.0, 0.0, 0.0))
        source.inform_true(RobotState(1.0, 2.0, 0.4))
        got = source.step(np.zeros(2), np.zeros(4), 0.1)
        self.assertEqual(got, RobotState(1.0, 2.0, 0.4))
        self.assertTrue(source.uses_true_pose)

    def test_odometry_advances_through_a_blocked_command(self) -> None:
        source = OdometrySource(seed=0, sigma_v=0.0, sigma_omega=0.0)
        env = NavEnv(pose_source=source, sensor_sigma=0.0)
        start = RobotState(0.36, 4.0, math.pi)
        env.reset(options={"start": start, "goal": (8.0, 4.0), "sensor_seed": 1})
        _, _, _, _, info = env.step(np.array([0.8, 0.0], dtype=np.float32))
        self.assertTrue(info["collided"])
        self.assertAlmostEqual(info["true_pose"][0], start.x)
        self.assertAlmostEqual(info["estimate"][0], start.x - 0.08)
        self.assertFalse(source.uses_true_pose)

    def test_odometry_noise_is_repeatable(self) -> None:
        action = np.array([0.4, 0.2], dtype=np.float32)
        ranges = np.zeros(4, dtype=np.float32)
        first = OdometrySource(seed=4, sigma_v=0.05, sigma_omega=0.05)
        second = OdometrySource(seed=4, sigma_v=0.05, sigma_omega=0.05)
        other = OdometrySource(seed=5, sigma_v=0.05, sigma_omega=0.05)
        start = RobotState(1.0, 1.0, 0.2)
        first.reset(start)
        second.reset(start)
        other.reset(start)
        left = [first.step(action, ranges, 0.1) for _ in range(4)]
        right = [second.step(action, ranges, 0.1) for _ in range(4)]
        different = [other.step(action, ranges, 0.1) for _ in range(4)]
        for pose, again in zip(left, right):
            self.assertEqual(pose, again)
        self.assertFalse(
            all(pose.x == again.x and pose.y == again.y for pose, again in zip(left, different))
        )

    def test_a_persistent_bias_holds_one_offset(self) -> None:
        source = PersistentBiasSource(0.5, 0.4, seed=3)
        start = RobotState(1.0, 1.0, 0.2)
        first = source.reset(start)
        again = PersistentBiasSource(0.5, 0.4, seed=3)
        self.assertEqual(again.reset(start), first)
        moved = RobotState(1.4, 1.2, 0.5)
        source.inform_true(moved)
        second = source.step(np.zeros(2), np.zeros(4), 0.1)
        self.assertAlmostEqual(second.x - moved.x, first.x - start.x)
        self.assertAlmostEqual(second.y - moved.y, first.y - start.y)
        self.assertAlmostEqual(
            math.atan2(math.sin(second.yaw - moved.yaw), math.cos(second.yaw - moved.yaw)),
            math.atan2(math.sin(first.yaw - start.yaw), math.cos(first.yaw - start.yaw)),
        )
        exact = PersistentBiasSource(0.0, 0.0, seed=1)
        self.assertEqual(exact.reset(start), start)

    def test_zero_pose_noise_matches_the_truth(self) -> None:
        source = NoisyPoseSource(0.0, 0.0, seed=1)
        start = RobotState(1.0, 2.0, 0.3)
        self.assertEqual(source.reset(start), start)
        source.inform_true(RobotState(1.5, 2.0, 0.3))
        self.assertEqual(source.step(np.zeros(2), np.zeros(4), 0.1), RobotState(1.5, 2.0, 0.3))


class WeightSummaryTest(unittest.TestCase):
    def test_actor_selection_skips_the_critic_and_target(self) -> None:
        state = {
            "actor.mu.0.weight": torch.ones(2, 3),
            "actor_target.mu.0.weight": torch.ones(2, 3) * 5,
            "critic.qf0.0.weight": torch.ones(4, 4),
        }
        selected = select_actor(state, ("actor.",))
        self.assertEqual(list(selected), ["actor.mu.0.weight"])
        self.assertEqual(tuple(selected["actor.mu.0.weight"].shape), (2, 3))

    def test_relative_change_from_a_known_shift(self) -> None:
        before = {"actor.mu.weight": torch.zeros(2, 2)}
        after = {"actor.mu.weight": torch.ones(2, 2)}
        change = actor_change(before, after)
        self.assertEqual(change["numel"], 4.0)
        self.assertAlmostEqual(change["init_l2"], 0.0)
        self.assertAlmostEqual(change["delta_l2"], 2.0)
        self.assertAlmostEqual(change["final_l2"], 2.0)


if __name__ == "__main__":
    unittest.main()
