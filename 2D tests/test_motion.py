import math
import unittest

import numpy as np

from nav.grid import OccupancyGrid, make_room
from nav.robot import RobotState, move, propagate


class PropagateTest(unittest.TestCase):
    def test_straight_along_x(self) -> None:
        state = propagate(RobotState(0.0, 0.0, 0.0), v=1.0, omega=0.0, dt=1.0)
        self.assertAlmostEqual(state.x, 1.0)
        self.assertAlmostEqual(state.y, 0.0)
        self.assertAlmostEqual(state.yaw, 0.0)

    def test_straight_along_y(self) -> None:
        state = propagate(RobotState(0.0, 0.0, math.pi / 2), v=1.0, omega=0.0, dt=2.0)
        self.assertAlmostEqual(state.x, 0.0, places=6)
        self.assertAlmostEqual(state.y, 2.0, places=6)

    def test_turn_in_place(self) -> None:
        state = propagate(RobotState(1.0, 2.0, 0.0), v=0.0, omega=math.pi / 2, dt=1.0)
        self.assertAlmostEqual(state.x, 1.0)
        self.assertAlmostEqual(state.y, 2.0)
        self.assertAlmostEqual(state.yaw, math.pi / 2)

    def test_yaw_wraps_to_pi(self) -> None:
        state = propagate(RobotState(0.0, 0.0, math.pi - 0.1), v=0.0, omega=1.0, dt=0.2)
        self.assertAlmostEqual(state.yaw, -math.pi + 0.1)

    def test_constant_curvature_quarter_circle(self) -> None:
        # v / omega = 1 m, so a quarter turn ends one radius along +y.
        state = propagate(RobotState(0.0, 0.0, 0.0), v=1.0, omega=1.0, dt=math.pi / 2)
        self.assertAlmostEqual(state.x, 1.0, places=6)
        self.assertAlmostEqual(state.y, 1.0, places=6)
        self.assertAlmostEqual(state.yaw, math.pi / 2, places=6)


class GridTest(unittest.TestCase):
    def setUp(self) -> None:
        grid = np.zeros((5, 5), dtype=np.uint8)
        grid[2, 2] = 1
        self.grid = OccupancyGrid(grid=grid, resolution=1.0)

    def test_occupied_and_free_points(self) -> None:
        self.assertTrue(self.grid.is_occupied(2.5, 2.5))
        self.assertFalse(self.grid.is_occupied(0.5, 0.5))

    def test_outside_map_is_occupied(self) -> None:
        self.assertTrue(self.grid.is_occupied(-0.1, 0.5))

    def test_disk_misses_and_hits_obstacle(self) -> None:
        self.assertFalse(self.grid.in_collision(1.2, 2.5, radius=0.5))
        self.assertTrue(self.grid.in_collision(1.6, 2.5, radius=0.5))

    def test_disk_leaving_the_map_collides(self) -> None:
        self.assertTrue(self.grid.in_collision(0.2, 0.5, radius=0.3))

    def test_distance_to_an_occupied_cell(self) -> None:
        self.assertAlmostEqual(self.grid.distance_to_occupied(0.5, 0.5), math.hypot(1.5, 1.5))
        self.assertEqual(self.grid.distance_to_occupied(2.5, 2.5), 0.0)

    def test_room_has_walls_and_an_obstacle(self) -> None:
        room = make_room(10.0, 8.0, resolution=0.5, obstacles=[(4.0, 3.0, 6.0, 5.0)])
        self.assertTrue(room.is_occupied(0.1, 1.0))
        self.assertTrue(room.is_occupied(5.0, 4.0))
        self.assertFalse(room.is_occupied(1.0, 1.0))


class MoveTest(unittest.TestCase):
    def setUp(self) -> None:
        grid = np.zeros((5, 5), dtype=np.uint8)
        grid[2, 2] = 1
        self.grid = OccupancyGrid(grid=grid, resolution=1.0)

    def test_free_motion(self) -> None:
        state, collided = move(
            RobotState(0.5, 0.5, 0.0), v=1.0, omega=0.0, dt=1.0, grid=self.grid, radius=0.2
        )
        self.assertFalse(collided)
        self.assertAlmostEqual(state.x, 1.5)
        self.assertAlmostEqual(state.y, 0.5)

    def test_blocked_motion_stays_put(self) -> None:
        start = RobotState(0.5, 2.5, 0.0)
        state, collided = move(start, v=2.0, omega=0.0, dt=1.0, grid=self.grid, radius=0.2)
        self.assertTrue(collided)
        self.assertEqual(state, start)


if __name__ == "__main__":
    unittest.main()
