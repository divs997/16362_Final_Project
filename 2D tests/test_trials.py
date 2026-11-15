import math
import unittest

from nav.env import experiment_room
from nav.evaluate import paired_bootstrap_diff, wilson_interval
from nav.trials import generate_trials


class TrialListTest(unittest.TestCase):
    def test_lists_are_separated_and_repeatable(self) -> None:
        room = experiment_room()
        first = generate_trials(seed=362)
        second = generate_trials(seed=362)
        self.assertEqual(len(first["validation"]), 20)
        self.assertEqual(len(first["test"]), 30)
        flat = first["validation"] + first["test"]
        again = second["validation"] + second["test"]
        for trial, repeat in zip(flat, again):
            self.assertEqual(trial, repeat)
            self.assertGreaterEqual(
                math.hypot(trial.goal_x - trial.start_x, trial.goal_y - trial.start_y), 4.0
            )
            self.assertFalse(room.in_collision(trial.start_x, trial.start_y, 0.2))
            self.assertFalse(room.in_collision(trial.goal_x, trial.goal_y, 0.2))


class IntervalTest(unittest.TestCase):
    def test_wilson_covers_none_and_all(self) -> None:
        low, _ = wilson_interval(0, 20)
        _, high = wilson_interval(20, 20)
        self.assertEqual(low, 0.0)
        self.assertEqual(high, 1.0)

    def test_paired_difference_of_opposite_outcomes(self) -> None:
        diff = paired_bootstrap_diff([True] * 10, [False] * 10, seed=0)
        self.assertAlmostEqual(diff["diff"], 1.0)
        self.assertGreater(diff["low"], 0.9)


if __name__ == "__main__":
    unittest.main()
