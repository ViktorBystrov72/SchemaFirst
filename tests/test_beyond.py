"""Tests for the descriptive class-on-one-repeat, outcome-on-the-other analysis."""

from itertools import product
import unittest

import numpy as np
import beyond
from beyond import Question, cell, pool, strata, divide, statistics


def obs(i, k, classes, v, same=True):
    return Question(i, k, same, classes, tuple((a, a * 5.0, -a * 10.0) for a in v))


class RepeatAssociation(unittest.TestCase):
    def test_classify_only_first_and_score_only_second(self):
        q = [
            obs(0, 5, (False, False), (20, 1)),
            obs(1, 5, (True, False), (-20, 4)),
            obs(2, 5, (True, False), (-20, 6)),
        ]
        weights = np.array([[1, 1, 1], [3, 0, 0], [0, 1, 2], [1, 2, 0]], dtype=float)
        report, boot = cell(q, weights)
        groups = report["paths"]["all"]
        self.assertIsNone(groups["class1"]["stats"]["positive"])
        self.assertEqual(groups["class0"]["stats"]["passes"]["estimate"], -4)
        self.assertAlmostEqual(groups["class0"]["weight"], 2 / 3)
        self.assertEqual(groups["combined"]["stats"]["draws"], 1)
        self.assertEqual(groups["combined"]["stats"]["passes"]["low"], -3)
        self.assertFalse(groups["combined"]["stats"]["positive"])
        self.assertTrue(np.isnan(boot["all"][1:3]).all())

    def test_strata_must_share_k(self):
        q = [
            obs(0, 2, (False, False), (3, 4)),
            obs(1, 4, (True, True), (1, 0)),
        ]
        r, sims = cell(q, np.ones((6, 2)))
        self.assertTrue(np.isnan(sims["all"]).all())
        self.assertEqual(r["paths"]["all"]["combined"]["weight"], 0)
        self.assertIsNone(pool({"x": sims["all"]})["direction_supported"])

    def test_stratum_overlap_weights(self):
        # K=3 gives h=1/2 and a contrast of 3. K=7 gives h=3/4 and a
        # contrast of -4. No cross-stratum comparison is allowed.
        q = [
            obs(0, 3, (False, True), (1, 7)),
            obs(1, 3, (True, False), (1, 4)),
            obs(0, 7, (False, False), (1, 1)),
            obs(2, 7, (True, False), (1, 3)),
            obs(3, 7, (True, False), (1, 5)),
            obs(4, 7, (True, False), (1, 7)),
        ]
        w = np.ones((2, 5))
        a, n, _ = strata(q, 0, w, 1)
        self.assertEqual(n[0], 1.25)
        self.assertAlmostEqual(divide(a, n)[0, 0], -1.2)
        r, sims = cell(q, w)
        self.assertAlmostEqual(sims["all"][0, 0], -1.5 / 1.75)
        self.assertEqual(r["paths"]["all"]["class1"]["weight"], 0.5)

    def test_group_multiplicity_and_limits(self):
        q = [obs(i, 3, (False, False), (i, i)) for i in range(5)]
        q += [obs(i, 3, (True, True), (0, 0), same=i != 5) for i in range(5, 10)]
        weights = np.array([[1] * 10, [1, 0, 2, 0, 2, 1, 1, 1, 1, 1]], float)
        r, sims = cell(q, weights)
        self.assertEqual(r["same"], 9)
        self.assertAlmostEqual(sims["five_groups"][1, 0], 12 / 5)
        self.assertTrue(np.isfinite(sims["same_ids"]).all())
        q[-1] = obs(5, 3, (True, True), (0, 0))
        self.assertTrue(np.isnan(cell(q, weights)[1]["five_groups"]).all())

    def test_no_extrapolation_from_empty_or_rejected_groups(self):
        r, sims = cell([None] * 3, np.ones((4, 2)))
        self.assertEqual((r["n"], r["eligible"]), (3, 0))
        self.assertEqual(
            r["paths"]["same_ids"]["combined"]["stats"]["ms"]["high"], None
        )
        self.assertTrue(np.isnan(sims["all"]).all())

    def test_cell_weights_are_renormalized_by_draw(self):
        a = np.array([[2.0, 3.0, -1.0], [2.0, 3.0, 4.0], [np.nan] * 3, [np.nan] * 3])
        b = np.array([[4.0, 7.0, -2.0], [np.nan] * 3, [2.0, 2.0, 20.0], [np.nan] * 3])
        p = pool({"a": a, "b": b})
        self.assertEqual(p["supported_cells"], 2)
        self.assertEqual(p["draws_by_cells"], {"0": 1, "1": 2})
        self.assertEqual(p["stats"]["ms"]["estimate"], 5)
        self.assertEqual(p["stats"]["passes"]["high"], 2)
        self.assertTrue(p["direction_supported"])
        self.assertTrue(np.all(np.isnan(a[2])))

    def test_nonpositive_interval_not_supported(self):
        a = np.array([[2.0, 3.0, 5.0], [2.0, -3.0, 4.0], [1.0, 1.0, 5.0]])
        self.assertFalse(pool({"a": a})["direction_supported"])
        self.assertTrue(statistics(a)["positive"])
        a[0, 0] = 0.0
        self.assertFalse(statistics(a)["positive"])

    def test_weighted_vector_matches_literal_duplication(self):
        rng = np.random.default_rng(665)
        q = [
            obs(
                i % 9,
                3 + i % 2,
                tuple(map(bool, rng.integers(0, 2, 2))),
                tuple(map(int, rng.integers(-3, 4, 2))),
            )
            for i in range(17)
        ]
        w = np.vstack([np.ones(9), rng.integers(0, 3, (100, 9))])
        _, boot = cell(q, w)
        for j, wj in enumerate(w):
            qs = [entry for entry in q for _ in range(int(wj[entry.group]))]
            estimates = []
            weights = []
            for rep, k in product([0, 1], [3, 4]):
                arms = [
                    [
                        entry.values[1 - rep][0]
                        for entry in qs
                        if entry.k == k and entry.beyond[rep] == x
                    ]
                    for x in [False, True]
                ]
                if min(map(len, arms)):
                    estimates.append(np.mean(arms[0]) - np.mean(arms[1]))
                    weights.append(1 / (1 / len(arms[0]) + 1 / len(arms[1])))
            if weights:
                self.assertAlmostEqual(
                    boot["all"][j, 0], np.average(estimates, weights=weights)
                )
            else:
                self.assertTrue(np.isnan(boot["all"][j, 0]))

    def test_no_external_cells_in_held_set(self):
        tags = [beyond.arm(m, s) for m, s in product(beyond.MODELS, beyond.SUITES)]
        self.assertEqual(tags.count("source"), 12)
        self.assertEqual(sum(t in ("A", "B", "C") for t in tags), 36)
        self.assertEqual(tags.count("external"), 16)


if __name__ == "__main__":
    unittest.main()
