"""Unit tests for the follow-up study, independent of timing files."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from history_policy import Observation
from history_cost import (
    describe,
    head,
    log_decisions,
    isolate,
    pilot_durations,
    MODELS,
    SELECTORS,
    measure_cases,
    by_latency,
)
from history import (
    POLICIES,
    BASES,
    METHODS,
    CHECKS_AC,
    SCENARIOS,
    accepted_gain,
    payback,
    check_decision,
    quantiles,
    per_request,
    diagnostics,
    contrasts,
    cell_weight,
    evaluation_weights,
    conditional,
)
from assets import SUITES


class LogsTest(unittest.TestCase):
    def test_truncate_after_emitted_prefix(self):
        # Input stops inside the next DFlash step. The log prices are absent.
        e = dict(
            method="dflash",
            ids=[17, 21, 22, 23, 24],
            log=[["prefill"], ["dflash", [], [], 1]],
        )
        candidate = head(e, dict(schema=[17, 21, 22]))
        self.assertEqual(candidate, Observation((17, 21, 22), (17, 21, 22), 1))
        self.assertEqual(candidate.matches(), 2)
        e["method"] = "schema"
        with self.assertRaises(ValueError):
            head(e, dict(schema=[17, 21, 22]))

    def test_first_observation_only(self):
        candidates = {
            (m, f"{s}-{i}", 0): Observation((1, 2), (1, 2), 0)
            for s in SUITES
            for m in MODELS
            for i in range(16)
        }

        def case(s, i):
            return SimpleNamespace(group=f"{s}-{i}", suite=s, fold=int(i >= 8))

        cases = {f"{s}-{i}": case(s, i) for s in SUITES for i in range(16)}
        design = {
            s: [
                [[f"{s}-{i + 8 * (f == 0)}" for i in range(8)] for _ in range(101)]
                for f in range(4)
            ]
            for s in SUITES
        }
        # There are no repeat-1 records, latency observations or labels in this input.
        result = isolate(candidates, design, cases)
        self.assertEqual(len(result), 9696)
        self.assertTrue(all(x["history"] for x in result.values()))
        design["bfcl"][0][1][2] = "bfcl-2"
        with self.assertRaisesRegex(ValueError, "overlap"):
            isolate(candidates, design, cases)
        design["bfcl"][0][1][2] = "bfcl-8"
        with self.assertRaisesRegex(ValueError, "overlap"):
            isolate(candidates, design, cases)

    def test_ineligible_contribution(self):
        row = Observation((2, 4), (10, 5), 7)
        record = log_decisions([row] * 8)
        self.assertEqual(
            record, dict(eligible=0, signal=0, potential=0, history=False, length=False)
        )
        candidate = Observation((2, 4), (2, 5), 1)
        record = log_decisions([row] * 7 + [candidate])
        self.assertEqual(
            record, dict(eligible=1, signal=-1, potential=0, history=False, length=True)
        )

    def test_actual_is_diagnostic(self):
        d = dict(first="dflash", accepted=5, agree=True)
        s = dict(first="schema", accepted=4)
        self.assertEqual(accepted_gain(d, s), -1)
        for bad in (dict(d, agree=False), dict(d, first="stop")):
            self.assertIsNone(accepted_gain(bad, s))
        self.assertIsNone(accepted_gain(d, dict(s, first="dflash")))

    def test_reconstruction_requires_support(self):
        observed = diagnostics(
            [(True, True, False, 3), (True, True, False, 0), (True, False, False, None)]
        )
        self.assertEqual(observed["applicability_mismatch"], 1)
        self.assertEqual(observed["different"]["mae"], 1.5)
        self.assertIsNone(observed["same"]["mae"])
        self.assertIsNone(observed["same"]["exact_rate"])
        with self.assertRaisesRegex(ValueError, "identical"):
            diagnostics([(True, True, True, 1)])

    def test_four_pair_control(self):
        times = {
            ("m", u, r, k): 10
            + (r == 0 and u < 4 and k == "schema")
            + (r == 1 and k == "dflash")
            for r in range(2)
            for k in METHODS
            for u in range(8)
        }
        first = pilot_durations(times, "m", list(range(8)), False)
        both = pilot_durations(times, "m", list(range(8)), True)
        self.assertEqual(first, ((10,) * 4, (11,) * 4))
        self.assertFalse(by_latency(first))
        self.assertEqual(sum(map(len, both)), 32)
        self.assertTrue(by_latency(both))
        self.assertFalse(by_latency(((12,), (12,))))


class PriceTest(unittest.TestCase):
    def test_price_and_chronology(self):
        costs = {k: [96 * x for x in range(1, 51)] for k in SELECTORS}
        s = describe(costs)
        self.assertEqual(s["history"]["median"], 25.5)
        self.assertEqual(s["length"]["ns"], 26)
        costs["length"][12] = 0
        with self.assertRaisesRegex(ValueError, "timing"):
            describe(costs)

    def test_cpu_benchmark_validates_every_decision(self):
        orders = {k: [(1,)] for k in SELECTORS}
        expected = {k: [True] for k in SELECTORS}
        with patch("history_cost.RULES", {k: bool for k in SELECTORS}):
            with patch("history_cost.timed", return_value=([False], 40)):
                with self.assertRaisesRegex(ValueError, "changed"):
                    measure_cases(orders, expected)

    def test_lookup_and_hint_charged_once(self):
        out = {k: dict(ns=1000, prepare_ns=10, ready_ns=50) for k in POLICIES}
        cost = dict(calibrated=2, ridge=100)
        for route in (True, False):
            self.assertEqual(per_request("zero", route, out, cost), [1000] * 7)
            t = per_request("measured", route, out, cost)
            self.assertEqual(
                t, [1000, 1000, 1002, 1002, 1002, 1100 if route else 1140, 1002]
            )

    def test_break_even_ceiling_and_excess_cost(self):
        def case(h, d, t):
            return {
                s: {
                    k: {"history": h, "length": d, "timed8": t}.get(k, 0)
                    for k in POLICIES
                }
                for s in SCENARIOS
            }

        totals = {k: {"dflash": 111, "schema": 99}.get(k, 100) for k in POLICIES}
        # Weighted cost 10*3+20*7=170. Total D overhead 11 ns on ten requests.
        records = payback([case(10, 30, 10), case(20, 30, 20)], [3, 7], totals)
        for r in records.values():
            self.assertEqual(r["break_even"], dict(dflash=16, schema=None))
            self.assertEqual(r["saved_total_ms"]["100"]["length"], 13 / 1e6)
            self.assertEqual(r["saved_total_ms"]["100"]["timed8"], 0)
        totals["schema"] = 100
        r = payback([case(10, 20, 30)], [1], totals)["fresh"]
        self.assertIsNone(r["break_even"]["schema"])


class HeldoutTest(unittest.TestCase):
    def test_all_four_tests_required(self):
        def result():
            return {
                k: dict(
                    effects={"measured": {b: dict(ms=dict(lower95=1.0)) for b in BASES}}
                )
                for k in CHECKS_AC
            }

        self.assertTrue(check_decision(result()))
        for k in CHECKS_AC:
            for b in METHODS:
                r = result()
                r[k]["effects"]["measured"][b]["ms"]["lower95"] = 0.0
                self.assertFalse(check_decision(r))

    def test_cell_weights(self):
        for k in CHECKS_AC:
            weights = {
                m: sum(
                    cell_weight(m, s)[1] for s in SUITES if cell_weight(m, s)[0] == k
                )
                for m in MODELS
            }
            self.assertEqual(weights, {"g4_12": 0.25, "g4_31": 0.25, "llama_8": 0.5})

    def test_shared_resampling_by_group(self):
        cases = {
            str(i): SimpleNamespace(group=str(i), suite=s)
            for i, s in enumerate(
                ("bfcl", "bfcl", "graph_csv", "graph_dot", "sql_fixed", "sql_variable")
            )
        }
        rng = np.random.default_rng(886304)
        for dom, labels, w in evaluation_weights(cases, 37):
            self.assertEqual(len(labels), 2)
            draws = rng.integers(0, 2, size=(37, 2), dtype=np.int64)
            np.testing.assert_array_equal(w[:, 1], draws.sum(axis=1))
            np.testing.assert_array_equal(w.sum(axis=1), np.repeat(2, 37))
            self.assertIn(dom, ("bfcl", "graph", "sql"))

    def test_weights_inside_replicate(self):
        values = np.full((6, 2, len(POLICIES)), 1_000_000, dtype=np.int64)
        values[:4, :, 0] = 2_000_000
        w = np.array([[2, 0], [1, 1], [0, 2]], dtype=np.float64)
        data = conditional(values, [0, 0, 0, 0, 1, 1], w)
        np.testing.assert_allclose(data[:, 0, 0, 0], [2 / 3, 1, 2 / 3, 0])
        got = quantiles(data)["measured"]["dflash"]["ms"]
        self.assertAlmostEqual(got["lower95"], 1 / 15)
        self.assertAlmostEqual(got["estimate"], 2 / 3)
        self.assertAlmostEqual(data[0, 0, 0, 1], 40)
        with self.assertRaisesRegex(ValueError, "positive"):
            contrasts(np.array([2, 3, 0]))


if __name__ == "__main__":
    unittest.main()
