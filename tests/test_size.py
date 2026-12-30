"""Bounds and policies with manufactured times only."""

import math
import unittest
from itertools import product
from types import SimpleNamespace

import size
from assets import rows, ROOT
from predict import layout


def times(*rows):
    return [[int(x * 1e6) for x in row] for row in rows]


class Size(unittest.TestCase):
    def test_persistent_opposition(self):
        r = size.vector(times((10, 10, 9, 9), (100, 100, 120, 120)), 0)
        self.assertEqual(r["opposite_pct"], 100)
        self.assertEqual(r["stable_opposite_pct"], 100)
        self.assertEqual(r["repeat_switch_pct"], 0)
        self.assertAlmostEqual(r["minimum_mae"], 50 * math.log(4 / 3))
        self.assertAlmostEqual(r["hindsight_ms"], 0.5)
        self.assertAlmostEqual(r["hindsight_pp"], 5)
        self.assertEqual(r["held_repeat_ms"], 0.5)
        self.assertEqual(r["held_repeat_pp"], 5)
        self.assertAlmostEqual(r["excess_mae"], 0)

    def test_sign_instability(self):
        r = size.vector(times((20, 20, 10, 26), (20, 20, 30, 14)), 0)
        self.assertEqual(r["opposite_pct"], 100)
        self.assertEqual(r["stable_opposite_pct"], 0)
        self.assertEqual(r["repeat_switch_pct"], 100)
        self.assertEqual(r["hindsight_ms"], 1)
        self.assertEqual(r["fit0_eval1_ms"], -3)
        self.assertEqual(r["fit1_eval0_ms"], -5)
        self.assertEqual(r["held_repeat_ms"], -4)

    def test_tie_uses_d(self):
        self.assertEqual(
            size.choose_fit([0, -4, 4]), ([False, False, True], [False] * 3)
        )
        r = size.vector(times((10, 10, 10, 10), (10, 10, 10, 10)), 0.5)
        self.assertEqual(r["minimum_mae"], 0)
        self.assertEqual(r["excess_mae"], 50)
        self.assertEqual(r["repeat_ties_pct"], 100)
        self.assertEqual(r["pooled_ties_pct"], 100)
        self.assertEqual(r["opposite_pct"], 0)
        self.assertEqual(r["held_repeat_pp"], 0)

    def test_normalization_may_switch_the_choice(self):
        v = size.vector(times((10, 10, 5, 5), (100, 100, 115, 115)), 0)
        self.assertEqual(v["hindsight_common_vs_d_ms"], 0)
        self.assertEqual(v["hindsight_common_vs_d_pp"], 17.5)
        self.assertEqual(v["hindsight_pp"], 7.5)
        self.assertEqual(v["hindsight_ms"], 2.5)

    def test_against_bruteforce(self):
        for n in (2, 3):
            for ds in product([4, 10, 13, 16], repeat=n):
                t = times(*[(10, 10, d, d) for d in ds])
                r = size.vector(t, 0.03)
                y = [100 * math.log(10 / d) for d in ds]
                oracle = min(sum(abs(b - a) for a in y) for b in y) / n
                self.assertAlmostEqual(r["minimum_mae"], oracle)
                separate = min(sum(v) for v in product(*[(10, d) for d in ds]))
                self.assertAlmostEqual(
                    r["hindsight_ms"], (min(sum(ds), 10 * n) - separate) / n
                )
        with self.assertRaises(ValueError):
            size.vector([[1, 1, 1, 1]], 0)
        with self.assertRaises(ValueError):
            size.vector([[1, 1, 1, 1], [2, 3, 4, 0]], 0)

    def test_guards(self):
        z = dict(
            id="t",
            prompt_len=5,
            prompt_sha="a",
            schema=[1, 3],
            prefix_len=2,
            block=16,
            suite="graph_csv",
        )
        g = SimpleNamespace(fold=3, group="g")
        f = {(m, "t"): dict(z) for m in size.SERIES["q35"]}
        p = {k: dict(z, y_hat={"ridge": 0.5}, group="g", fold=3) for k in f}
        self.assertEqual(size.common("q35", "t", f, p, g), 0.5)
        f["q35_4", "t"]["prompt_sha"] = "b"
        with self.assertRaises(ValueError):
            size.common("q35", "t", f, p, g)
        f["q35_4", "t"]["prompt_sha"] = "a"
        p["q35_4", "t"]["y_hat"]["ridge"] = 0.2
        with self.assertRaises(ValueError):
            size.common("q35", "t", f, p, g)

    def test_all_cells(self):
        x = layout()
        f = {(r["model"], r["id"]): r for r in rows(ROOT / "data/features.jsonl")}
        p = {
            k: dict(v, group=x[k[1]].group, fold=x[k[1]].fold, y_hat={"ridge": 0.02})
            for k, v in f.items()
        }
        t = {
            k: [100, 100, 90, 90]
            if k[0] in {"q35_4", "q3_4", "g4_12"}
            else [100, 100, 110, 110]
            for k in f
        }
        result = size.study(x, f, p, t, draws=12)
        self.assertEqual(result["pools"]["balanced"]["cells"], 24)
        self.assertEqual(result["pools"]["A"]["families"], ("g4",))
        self.assertEqual(result["pools"]["B"]["families"], ("q35",))
        self.assertEqual(
            result["pools"]["C"]["metrics"]["stable_opposite_pct"]["low"], 100
        )
        self.assertAlmostEqual(
            result["pools"]["balanced"]["metrics"]["hindsight_pp"]["estimate"],
            (5 + 5 + 10 / 3) / 3,
        )
        self.assertEqual(result["cells"]["g4"]["bfcl"]["stable"], 658)
