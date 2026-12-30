"""Unseen-group selection, price accounting and quality checks with artificial times."""

from collections import defaultdict
import unittest
from types import SimpleNamespace

import calibrate as cal
import choice_cost as select
from predict import layout


class Choice(unittest.TestCase):
    def test_calibration_is_disjoint_and_paired(self):
        cells = layout()
        plan = select.allocate(cells)
        seen = 0
        for suite, folds in plan.items():
            reps = {}
            for uid in sorted(cells):
                if cells[uid].suite == suite:
                    reps.setdefault(cells[uid].group, uid)
            for j, lists in enumerate(folds):
                self.assertEqual(len(lists), 101)
                for sample in lists:
                    self.assertEqual(len(sample), 8)
                    self.assertEqual(len({cells[u].group for u in sample}), 8)
                    for u in sample:
                        self.assertEqual(u, reps[cells[u].group])
                        self.assertNotEqual(cells[u].fold, j)
                    seen += 1
        self.assertEqual(seen, 3232)
        self.assertEqual(select.allocate(dict(reversed(list(cells.items())))), plan)

    def test_tie_or_single_change(self):
        t = {
            ("m", u, r, k): 31 for r in range(2) for u in range(8) for k in cal.METHODS
        }
        self.assertEqual(select.choose(t, "m", range(8)), (False, 992))
        t["m", 2, 1, "schema"] -= 1
        self.assertEqual(select.choose(t, "m", range(8)), (True, 991))
        t["m", 2, 0, "schema"] += 2
        self.assertEqual(select.choose(t, "m", range(8)), (False, 993))

    def test_recovery(self):
        self.assertEqual(cal.divide_up(63, 7), 9)
        self.assertEqual(cal.divide_up(64, 7), 10)
        self.assertEqual(cal.divide_up(10**18 + 1, 10**6), 10**12 + 1)
        self.assertIsNone(cal.divide_up(63, 0))
        self.assertIsNone(cal.divide_up(63, -1))
        with self.assertRaises(ValueError):
            cal.divide_up(0, 3)

    def test_only_d_pays_extra(self):
        d = {"ns": 100}
        s = {"ns": 96, "ready_ns": 27, "prepare_ns": 20}
        cost = {"ridge": 5, "calibrated": 3}
        for flag in (True, False):
            zero, measured = cal.policy_times(
                defaultdict(list),
                d,
                s,
                flag,
                s if flag else d,
                d,
                cost,
                "dflash",
                "schema",
            )
            self.assertEqual(zero, [100, 96, 96 if flag else 100, 100, 96, 100])
            self.assertEqual(measured, [100, 96, 101 if flag else 112, 100, 96, 103])
        s["ready_ns"] = 19
        with self.assertRaises(ValueError):
            cal.policy_times(
                defaultdict(list), d, s, True, s, s, cost, "dflash", "schema"
            )

    def test_fold_weight_and_no_average_of_ratios(self):
        def synth(n, c, t, b):
            x = {
                "questions": n,
                "attempts": n * 2,
                "schema_questions": n,
                "ridge_schema_questions": 0,
                "cost_ns": c,
                "quality": {"ar": {"lost": 1}},
            }
            for v in cal.VERSIONS:
                x[v] = {m: cal.compare(b, t, c * n * 2, 2 * n) for m in cal.BASES}
            return x

        small = synth(1, 500, 99, 100)
        large = synth(3, 1500, 270, 300)
        total = cal.combine([small, large])
        self.assertEqual(total["cost_ns"], 1250)
        r = total["zero"]["dflash"]
        self.assertEqual(r["break_even"], 323)  # 10,000 / 31
        self.assertEqual(r["saved_ms"], 31 / 8e6)
        self.assertEqual(total["quality"]["ar"]["lost"], 2)

    def test_actions_are_not_scores(self):
        def row(i, action, ids, ok):
            return dict(
                id=str(i),
                model="m",
                rep=0,
                strict=ok,
                done=bool(action),
                action=action,
                ids_sha=ids,
                text_sha=ids,
            )

        a = [
            row(0, "", "x", False),
            row(1, "A", "a", True),
            row(2, "B", "b", True),
            row(3, "C", "c", True),
        ]
        b = [
            row(0, "", "x", False),
            row(1, "A", "d", True),
            row(2, "C", "d", False),
            row(3, "", "x", False),
        ]
        cases = {str(i): SimpleNamespace(group="same") for i in range(4)}
        x = cal.quality(a, b, cases)
        self.assertEqual(
            (x["same_ids"], x["same_action"], x["different_action"]), (1, 1, 1)
        )
        self.assertEqual(
            (x["neither_parsed"], x["one_parsed"], x["both_parsed"]), (1, 1, 2)
        )
        self.assertEqual(
            (x["lost"], x["groups_lost"], x["calibrated_missing_eos"]), (2, 1, 2)
        )
        with self.assertRaises(ValueError):
            cal.quality(b, list(reversed(a)), cases)

    def test_lookup_and_forecast(self):
        fit = dict(means=[0] * 4, scales=[1] * 4, beta=[0, 0, 0, 0, 0])
        v = (("m", "s"), {("m", "s"): True}, fit, 32, 6, 16)
        self.assertTrue(select.static_choice(v))
        self.assertFalse(select.forecast_choice(v))
        fit["beta"] = [-0.3, 0, 0, 1, 0]
        self.assertTrue(select.forecast_choice(v))
        fit["beta"] = [-0.35, 0, 0, 1, 0]
        self.assertFalse(select.forecast_choice(v))

    def test_microbenchmark(self):
        d = {"ridge": [7952 * 900] * 50, "calibrated": [7952 * 123] * 50}
        v = select.describe(d, 7952)
        self.assertEqual(v["calibrated"], dict(median=123, ns=123, p05=123, p95=123))
        d["ridge"][3] = 0
        with self.assertRaises(ValueError):
            select.describe(d, 7952)
