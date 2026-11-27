import math
import unittest

from nav.confirm import choose_driver, lock_likelihood
from nav.env import experiment_room
from nav.evaluate import paired_bootstrap_diff, wilson_interval
from nav.trials import Trial, _near_existing, generate_disjoint_trials, generate_trials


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

    def test_confirmatory_trips_avoid_a_saved_pair(self) -> None:
        saved = Trial(1.0, 1.0, 0.0, 8.0, 6.0, 1, 2)
        fresh = generate_disjoint_trials([saved], n=3, seed=5, near_m=1.0)
        self.assertEqual(len(fresh), 3)
        for trial in fresh:
            self.assertFalse(
                _near_existing([saved], trial.start_x, trial.start_y, trial.goal_x, trial.goal_y, near_m=1.0)
            )


class ConfirmRuleTest(unittest.TestCase):
    def test_a_gap_whose_interval_includes_zero_is_not_usable(self) -> None:
        reports = [
            _report("wide", 0.9, low=-0.01),
            _report("tight", 0.85, low=0.04),
        ]
        self.assertEqual(choose_driver(reports)["tag"], "tight")

    def test_the_sum_model_locks_to_the_mean_when_the_cloud_collapses(self) -> None:
        rows = [
            {"n_particles": 300, "likelihood": "sum", "mean_neff": 1.2},
            {"n_particles": 300, "likelihood": "sum", "mean_neff": 1.4},
            {"n_particles": 300, "likelihood": "mean", "mean_neff": 40.0},
        ]
        self.assertEqual(lock_likelihood(rows), "mean")


def _report(tag: str, rate: float, low: float) -> dict:
    return {
        "tag": tag,
        "ground_truth": {"success_rate": rate},
        "bias_gap": {"low": low},
    }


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
