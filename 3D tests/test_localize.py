import math
import unittest

import numpy as np

from nav.drives import DRIVES, run_drive
from nav.particles import ParticleFilter, ParticleFilterSource, _propagate_many
from nav.robot import RobotState, propagate
from nav.scene3d import Box, Scene3D, experiment_room
from nav.sensor3d import RangeSensor3D


class SceneTest(unittest.TestCase):
    def test_forward_beam_hits_the_far_wall(self) -> None:
        scene = Scene3D(10.0, 8.0, 2.5)
        origin = np.array([[1.0, 4.0, 0.3]])
        direction = np.array([[1.0, 0.0, 0.0]])
        distance = scene.raycast(origin, direction, max_range=20.0)[0]
        self.assertAlmostEqual(distance, 9.0, places=5)

    def test_horizontal_beam_clears_a_low_box(self) -> None:
        scene = experiment_room()
        origin = np.array([[6.0, 1.8, 0.3]])
        direction = np.array([[1.0, 0.0, 0.0]])
        distance = scene.raycast(origin, direction, max_range=20.0)[0]
        self.assertAlmostEqual(distance, 4.0, places=5)

    def test_downward_beam_hits_the_low_box(self) -> None:
        scene = experiment_room()
        elevation = -0.15
        origin = np.array([[6.0, 1.8, 0.3]])
        direction = np.array([[math.cos(elevation), 0.0, math.sin(elevation)]])
        distance = scene.raycast(origin, direction, max_range=20.0)[0]
        expected = (7.2 - 6.0) / math.cos(elevation)
        self.assertAlmostEqual(distance, expected, places=4)

    def test_upward_beam_hits_the_hanging_board(self) -> None:
        scene = experiment_room()
        elevation = 0.35
        origin = np.array([[2.5, 4.2, 0.3]])
        direction = np.array([[0.0, math.cos(elevation), math.sin(elevation)]])
        distance = scene.raycast(origin, direction, max_range=20.0)[0]
        expected = (1.0 - 0.3) / math.sin(elevation)
        self.assertAlmostEqual(distance, expected, places=4)

    def test_robot_passes_under_the_board_and_stops_on_the_low_box(self) -> None:
        scene = experiment_room()
        self.assertFalse(scene.collides(2.5, 5.5, radius=0.2, body_height=0.45))
        self.assertTrue(scene.collides(7.8, 1.8, radius=0.2, body_height=0.45))


class SensorTest(unittest.TestCase):
    def test_noisy_scan_matches_the_beam_count_and_stays_in_range(self) -> None:
        sensor = RangeSensor3D(experiment_room(), n_azimuth=8, elevations=(-0.2, 0.0, 0.35), sigma=0.05, seed=1)
        ranges = sensor.measure(1.5, 1.5, 0.0)
        self.assertEqual(ranges.shape, (sensor.n_beams,))
        self.assertTrue(np.all(ranges >= 0.0))
        self.assertTrue(np.all(ranges <= sensor.max_range))

    def test_batch_scan_matches_a_single_pose(self) -> None:
        sensor = RangeSensor3D(Scene3D(10.0, 8.0, 2.5), sigma=0.0, seed=0)
        alone = sensor.scan(1.5, 1.5, 0.4)
        batch = sensor.scan(np.array([1.5, 3.0]), np.array([1.5, 2.0]), np.array([0.4, -0.2]))
        np.testing.assert_allclose(batch[0], alone)


class ParticleTest(unittest.TestCase):
    def test_batch_motion_matches_the_unicycle_step(self) -> None:
        state = propagate(RobotState(1.0, 2.0, 0.3), v=0.4, omega=-0.5, dt=0.2)
        x, y, yaw = _propagate_many(
            np.array([1.0]),
            np.array([2.0]),
            np.array([0.3]),
            np.array([0.4]),
            np.array([-0.5]),
            0.2,
        )
        self.assertAlmostEqual(x[0], state.x, places=6)
        self.assertAlmostEqual(y[0], state.y, places=6)
        self.assertAlmostEqual(yaw[0], state.yaw, places=6)

    def test_reset_spreads_an_equally_weighted_cloud_around_the_start(self) -> None:
        sensor = RangeSensor3D(experiment_room(), sigma=0.05, seed=2)
        pf = ParticleFilter(sensor, n_particles=80, seed=3, init_sigma_xy=0.2, init_sigma_yaw=0.05)
        start = RobotState(1.5, 1.5, 0.2)
        estimate = pf.reset(start)
        self.assertAlmostEqual(float(np.sum(pf.weights)), 1.0)
        self.assertTrue(np.allclose(pf.weights, pf.weights[0]))
        self.assertLess(math.hypot(estimate.x - start.x, estimate.y - start.y), 0.15)
        self.assertTrue(np.all(np.linalg.norm(pf.particles[:, :2] - np.array([start.x, start.y]), axis=1) < 1.0))

    def test_mean_likelihood_keeps_a_second_guess_alive(self) -> None:
        sensor = RangeSensor3D(Scene3D(8.0, 8.0, 2.5), sigma=0.05, seed=0)
        measured = sensor.scan(2.0, 2.0, 0.0)
        alive = {}
        for mode in ("sum", "mean"):
            particle_filter = ParticleFilter(sensor, n_particles=2, seed=1, likelihood=mode)
            particle_filter.particles[0] = (2.0, 2.0, 0.0)
            particle_filter.particles[1] = (2.05, 2.0, 0.0)
            particle_filter._weight(measured)
            alive[mode] = particle_filter.n_eff
        self.assertLess(alive["sum"], 1.05)
        self.assertGreater(alive["mean"], alive["sum"])

    def test_source_ignores_the_true_pose(self) -> None:
        sensor = RangeSensor3D(experiment_room(), sigma=0.05, seed=4)
        source = ParticleFilterSource(ParticleFilter(sensor, n_particles=40, seed=5))
        source.reset(RobotState(1.5, 1.5, 0.0))
        before = source.filter.particles.copy()
        source.inform_true(RobotState(8.0, 6.0, 1.0))
        np.testing.assert_array_equal(source.filter.particles, before)

    def test_filter_stays_closer_than_odometry(self) -> None:
        trace = run_drive(DRIVES["curve"])
        self.assertLess(float(np.mean(trace.pf_error)), float(np.mean(trace.odom_error)))
        self.assertLess(float(np.mean(trace.pf_error[-20:])), 0.5)


class DriveDemoTest(unittest.TestCase):
    """The same drives demo_3d_localize.py and the Webots playback can show."""

    def test_bar_drive_stops_the_robot_and_lets_odometry_through(self) -> None:
        trace = run_drive(DRIVES["bar"])
        self.assertGreater(sum(trace.hits), 0)
        self.assertLess(trace.true[-1].x, 4.0)
        self.assertGreater(trace.dead[-1].x, 4.6)
        self.assertLess(float(np.mean(trace.pf_error)), float(np.mean(trace.odom_error)))

    def test_low_box_drive_stops_the_body(self) -> None:
        trace = run_drive(DRIVES["low_box"])
        self.assertGreater(sum(trace.hits), 0)
        self.assertLess(trace.true[-1].x, 7.2)
        self.assertGreater(trace.dead[-1].x, 7.2)
        self.assertLess(float(np.mean(trace.pf_error)), float(np.mean(trace.odom_error)))

    def test_under_board_drive_crosses_the_board_footprint(self) -> None:
        trace = run_drive(DRIVES["under_board"])
        self.assertEqual(sum(trace.hits), 0)
        self.assertGreater(trace.true[-1].y, 4.0)
        self.assertLess(trace.true[-1].x, 3.5)
        self.assertGreater(trace.true[-1].x, 1.5)
        self.assertLess(float(np.mean(trace.pf_error)), 0.05)


class BoxTest(unittest.TestCase):
    def test_inverted_box_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Box(1.0, 0.0, 0.0, 0.0, 1.0, 1.0)


if __name__ == "__main__":
    unittest.main()
