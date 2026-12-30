from itertools import product
import unittest

from history_policy import Observation, choose_from_history


class HistoryPolicyTest(unittest.TestCase):
    def test_stops_and_mismatching_anchors(self):
        stop = Observation((8, 5), (8,), 0)
        other = Observation((8, 5), (5, 5, 5, 5), 3)
        for row in (stop, other):
            self.assertFalse(row.eligible)
            self.assertEqual(row.matches(), 0)
        for length_only in (True, False):
            self.assertFalse(
                choose_from_history([stop, other] * 4, length_only=length_only)
            )
            same = Observation((8, 5), (8, 5, 9), 1)
            self.assertTrue(
                choose_from_history([same, other] * 4, length_only=length_only)
            )

    def test_first_divergence_and_early_eos(self):
        self.assertEqual(Observation((2, 7, 1, 3, 4), (2, 7, 8, 3, 4), 2).matches(), 1)
        self.assertEqual(Observation((3, 5, 6, 7), (3, 5), 1).matches(), 1)
        self.assertEqual(Observation((5, 9, 3), (5, 8, 3), 1).matches(), 0)

    def test_reaches_beyond_first_verification(self):
        row = Observation((10, 20, 30, 40), (10, 20, 30, 40, 50), 1)
        self.assertEqual(row.matches(), 3)
        self.assertTrue(choose_from_history([row] * 8))

    def test_first_draft_can_outrun_a_short_proposal(self):
        row = Observation((10, 20), (10, 20), 7)
        self.assertFalse(choose_from_history([row] * 8))

    def test_length_only_can_be_too_optimistic(self):
        row = Observation((5, 8, 7), (5, 3, 7), 1)
        self.assertFalse(choose_from_history([row] * 8))
        self.assertTrue(choose_from_history([row] * 8, length_only=True))

    def test_sum_instead_of_majority(self):
        good = Observation((1, 4), (1, 4, 8), 0)
        bad = Observation((1, 4), (1, 4), 9)
        self.assertFalse(choose_from_history([bad] + [good] * 7))
        tie = Observation((1, 4), (1, 4), 8)
        self.assertTrue(choose_from_history([good] * 7 + [tie]))

    def test_monotone_relative_to_length(self):
        samples = [
            Observation((1, 2, 3), (1, x, y), n)
            for x, y, n in product([1, 2], [1, 3], range(4))
        ]
        for a, b in product(samples, repeat=2):
            for k in range(9):
                sample = [a] * k + [b] * (8 - k)
                if choose_from_history(sample):
                    self.assertTrue(choose_from_history(sample, length_only=True))

    def test_invalid_logs_and_count(self):
        for p, o, a in [
            ((1,), (1,), 0),
            ((2, 3), (), 0),
            ((2, False), (1, 9), 0),
            ((1, 9), (1, -1), 0),
            ((1, 9), (1,), 1),
            ((1, 9), (1, 9), -1),
            ((1, 9), (1, 9), True),
            ((1, 9, 8), (1, 9), 2),
        ]:
            with self.assertRaises(ValueError):
                Observation(p, o, a)
        for size in (0, 7, 9):
            with self.assertRaises(ValueError):
                choose_from_history([Observation((1, 2), (1, 2), 0)] * size)


if __name__ == "__main__":
    unittest.main()
