"""Block-order checks using artificial times and the input schedule only."""

from collections import defaultdict
import unittest

import numpy as np

from assets import rows
from order import PLAN, decision, estimate, positions
from plan import slots


class Schedule(unittest.TestCase):
    def test_first_question_is_also_last_and_slots_must_match(self):
        table = defaultdict(dict)
        for block in rows(PLAN):
            for uid, method, rep, slot in slots(block):
                cell = table[block["model"], block["suite"], method]
                cell[uid, rep] = dict(slot=slot, number=block["number"])
        first, counts = positions(table)
        self.assertEqual(len(first), 8)
        self.assertTrue(all(len(tasks) == 83 for tasks in first.values()))
        self.assertEqual(sum(counts.values()), 664)
        self.assertEqual((counts["dflash"], counts["schema"]), (166, 174))
        initial = next(rows(PLAN))
        uid, method = initial["first"][0]
        cell = table[initial["model"], initial["suite"], method]
        self.assertEqual((cell[uid, 0]["slot"], cell[uid, 1]["slot"]), (0, 3))
        cell[uid, 1]["slot"] = 0
        with self.assertRaisesRegex(ValueError, "misassigned row"):
            positions(table)


class OrderTests(unittest.TestCase):
    def test_group_weights_and_missing_subset(self):
        # Dropping the first two questions leaves a single cluster, so the
        # first bootstrap draw cannot be used for either side of a contrast.
        obs = np.array([[7, 2, 9, 2], [5, 1, 6, 2], [1, 2, 3, 2]]) * 1_000_000
        keep = [False, False, True]
        case = estimate(obs, keep, [0, 0, 1], np.array([[2, 0], [1, 1], [0, 2]]))
        self.assertEqual((case["draws"], case["supported"]), (3, 2))
        self.assertEqual(case["remaining"], 1)
        self.assertAlmostEqual(case["all"]["saved_ms"]["estimate"], 20 / 6)
        self.assertAlmostEqual(case["subset"]["throughput_pct"]["estimate"], 0)
        self.assertAlmostEqual(case["change"]["rep0_ms"]["estimate"], -1 - 8 / 3)
        self.assertAlmostEqual(case["change"]["saved_ms"]["high"], -20 / 6 * 0.025)
        self.assertAlmostEqual(case["change"]["saved_ms"]["low"], -20 / 6 * 0.975)
        self.assertAlmostEqual(
            case["change"]["throughput_pct"]["low"], -100 * 20 / 11 * 0.975
        )

    def test_empty_denominator_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty sensitivity"):
            estimate([[1, 2, 2, 1]], [False], [0], np.array([[1], [1]]))

    def test_intervals_touching_zero(self):
        for low, high, expected in [
            (0, 1, "overlap"),
            (-1, 0, "overlap"),
            (-3, -1, "D"),
            (1, 2, "S"),
        ]:
            self.assertEqual(decision(dict(low=low, high=high)), expected)


if __name__ == "__main__":
    unittest.main()
