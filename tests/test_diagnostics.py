import copy
from types import SimpleNamespace
import unittest

from assets import ROOT, MODELS, SUITES, rows
from synthetic_probes import pilot_memory
from cases import digest
from effects import draw_weights
from hardware import probes, capacities
from traces import same_path, position, mismatch, cohorts, process, selected_estimate
from plan import methods
from predict import layout


def event(method="schema", rep=0):
    ids = [1, 2, 4, 5]
    return dict(
        model="test",
        id="x",
        number=1,
        suite="bfcl",
        rep=rep,
        slot=0,
        method=method,
        block=4,
        ids=ids,
        ids_sha=digest(ids),
        hint=[1, 2, 3],
        text="msg",
        text_sha=digest("msg"),
        done=True,
        action="ok",
        strict=True,
        semantic=True,
        ok=True,
        valid=True,
        ns=1500000,
        prompt_len=19,
        rounds=3,
        log=[
            ["prefill", [], [1], 0, 1, 0, 9],
            [method, [2, 3], [2, 4, 7], 1, 2, 4, 19],
            ["dflash", [5, 1], [5, 2, 3], 1, 1, 4, 33],
        ],
    )


class Diagnostics(unittest.TestCase):
    def test_same_header(self):
        s = event()
        h = event("header")
        h["log"][1][-1] += 1
        self.assertTrue(same_path(s, h))
        h["log"][1][2][-1] += 1
        self.assertFalse(same_path(s, h))
        self.assertIsNone(mismatch(s, h))

    def test_mismatch(self):
        a = event()
        b = event("header")
        self.assertEqual(position(b, 1)["offset"], 1)
        self.assertIsNone(position(b, 4))
        with self.assertRaises(ValueError):
            position(b, 6)
        b["ids"][2] = 3
        a["action"] = b["action"] = ""
        change = mismatch(a, b)
        self.assertEqual(change["index"], 3)
        self.assertEqual(change["before"]["step"], 2)
        self.assertFalse(change["after"]["matched"])
        self.assertIsNone(change["same_action"])

    def test_process(self):
        events = [event(m, rep) for rep in (0, 1) for m in methods("bfcl")]
        index = {(e["model"], e["id"], e["rep"], e["method"]): e for e in events}
        c, diffs, examples = process(events, index)
        self.assertEqual(len(index), 0)
        self.assertEqual(c["same_hint"], 2)
        self.assertEqual(c["same_hint_trace_diff"], 0)
        self.assertEqual(c["repeat_comparisons"], 4)
        self.assertFalse(diffs or examples)
        with self.assertRaises(ValueError):
            process(events, index)

    def test_selected(self):
        cases = {k: SimpleNamespace(group=g) for k, g in zip("abcd", "AABC")}
        weights = draw_weights(["A", "B", "C"], 321, 200)
        r = selected_estimate(cases, list(cases), weights, {"a": 1, "b": 2, "c": 9})
        self.assertAlmostEqual(r["saved_ms"]["estimate"], 4)
        self.assertTrue(0 < r["draws"] < 200)
        self.assertEqual(r["groups"], 2)
        r = selected_estimate(cases, list(cases), weights, {"a": 1, "b": 2})
        self.assertIsNone(r["saved_ms"]["low"])
        r = selected_estimate(cases, list(cases), weights, {})
        self.assertIsNone(r["saved_ms"])

    def test_control_routes(self):
        facts = list(rows(ROOT / "data/features.jsonl"))
        table = {}
        for f in facts:
            for rep in (0, 1):
                for method in methods(f["suite"]):
                    table[f["model"], f["id"], rep, method] = dict(
                        ns=20_000_000
                        - 100_000 * (method == "schema")
                        + 200_000 * (method == "wrong"),
                        first=method,
                        accepted=0,
                        same_hint=f["schema"] == f["control"],
                        agree=True,
                    )
        actual = cohorts(table, layout(), draws=18)
        for m in MODELS:
            self.assertEqual(len(actual[m]), len(SUITES))
            self.assertAlmostEqual(
                actual[m]["bfcl"]["equal"]["saved_ms"]["estimate"], 0.1
            )
            rejected = actual[m]["sql_variable"]["rejected_applicable"]
            self.assertEqual(rejected["n"], 48)
            self.assertAlmostEqual(rejected["saved_ms"]["low"], -0.2)
        self.assertEqual(actual["llama_8"]["bfcl"]["different"]["n"], 0)

    def test_memory_vs_peak(self):
        a, b = pilot_memory()
        r = probes(a, b)
        self.assertEqual(r["pair_bytes"], r["target_joint_bytes"] + r["draft_bytes"])
        self.assertGreater(r["pair_s_peak"], r["pair_bytes"])
        fake = copy.deepcopy(b)
        fake["probes"][1]["runs"][3]["log"][1][3] = 1
        with self.assertRaises(ValueError):
            probes(a, fake)

    def test_capacity(self):
        q = [
            r
            for r in rows(ROOT / "data/features.jsonl")
            if r["model"] == "llama_8" and r["suite"] == "bfcl"
        ]
        d = capacities(q)
        self.assertEqual(d["same_control"], 658)
        self.assertEqual(d["mean_k"], 9)
        self.assertEqual(d["max_k"], 9)
