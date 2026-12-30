"""Transition checks with hand-built responses and times."""

from dataclasses import replace
from pathlib import Path
import unittest

from assets import MODELS, SUITES
from cases import COUNTS
from plan import methods
from transitions import (
    Output,
    agreement,
    common_k,
    main,
    matrix,
    opposition,
    state,
    tables,
)


def feature(uid="q", suite="graph_csv"):
    return dict(
        id=uid,
        suite=suite,
        prompt_sha="hash",
        prompt_len=20,
        block=16,
        prefix_len=3,
        schema=[10, 11, 12],
    )


def trial(accepted=2, ms=1, rounds=1, suite="graph_csv"):
    ar = Output([10, 11, 9], True, "x", "act", "ar", 0, 10_000_000, 6)
    d = replace(
        ar,
        first="dflash",
        accepted=accepted,
        ns=ar.ns + ms * 1_000_000,
        rounds=ar.rounds + rounds,
    )
    s = replace(ar, first="schema", accepted=2)
    return dict(zip(methods(suite), (ar, d, s, ar), strict=True))


def example():
    small = {("q", 0): trial(1, 1, 1), ("q", 1): trial(2, 2, 2)}
    large = {("q", 0): trial(3, -3, -1), ("q", 1): trial(2, -1, -2)}
    features = ({"q": feature()}, {"q": feature()})
    return small, large, features


class Transitions(unittest.TestCase):
    def test_signed_contribution_divides_by_all_pairs(self):
        m = matrix(*example(), "graph_csv", 1)
        self.assertEqual(m["denominator"], 2)
        self.assertEqual(m["k_questions"], {"2": 1})
        cell = m["matrix"]["lt"]["gt"]
        self.assertEqual(cell["n"], 1)
        self.assertEqual(cell["ms"]["smaller"], 1)
        self.assertEqual(cell["ms"]["larger"], -3)
        self.assertEqual(cell["ms"]["difference"], -4)
        self.assertEqual(cell["ms"]["contribution"], -2)
        self.assertEqual(cell["rounds"]["contribution"], -1)
        self.assertEqual(m["total"]["ms"]["difference"], -3.5)
        self.assertEqual(m["total"]["rounds"]["difference"], -3)
        empty = m["matrix"]["gt"]["lt"]
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["ms"]["difference"])
        self.assertEqual(empty["rounds"]["contribution"], 0)
        self.assertEqual(m["opposite_ms"]["stable"], 1)
        self.assertEqual(m["opposite_rounds"]["stable"], 1)

    def test_unavailable_order_and_residual(self):
        small, large, features = example()
        a, b = small["q", 0], large["q", 1]
        a["schema"] = replace(a["schema"], first="stop", ids=[9])
        self.assertEqual(state(a, 2), "anchor_mismatch")
        a["dflash"] = replace(a["dflash"], first="stop", ids=[9])
        self.assertEqual(state(a, 2), "anchor_stop")
        b["schema"] = replace(b["schema"], first="dflash")
        self.assertEqual(state(b, 2), "fallback")
        m = matrix(small, large, features, "graph_csv", 1)
        self.assertEqual(m["classified"], 0)
        self.assertEqual(m["unavailable"]["n"], 2)
        self.assertEqual(m["unavailable"]["cases"][0]["smaller"], "anchor_stop")
        self.assertEqual(m["unavailable"]["cases"][1]["larger"], "fallback")
        self.assertEqual(m["unavailable"]["ms"]["contribution"], -3.5)
        self.assertEqual(m["opposite_ms"]["stable"], 1)

    def test_both_directions_must_recur_for_the_same_id(self):
        data = {}
        patterns = {
            "a": [(1, -2)] * 2,
            "b": [(-1, 2)] * 2,
            "c": [(2, -3), (-1, 1)],
            "d": [(1, 0), (1, -1)],
        }
        for uid, reps in patterns.items():
            for r, (a, b) in enumerate(reps):
                data[uid, r] = ((a, 0), (b, 0))
        m = opposition(sorted(patterns), data, 0)
        self.assertEqual(m["stable"], 2)
        self.assertEqual(m["stable_share"], 0.5)
        first = m["directions"]["smaller_S_larger_D"]
        self.assertEqual(first["stable_ids"], ["a"])
        self.assertEqual(first["pooled"], 3)
        self.assertEqual(m["directions"]["smaller_D_larger_S"]["stable_ids"], ["b"])

    def test_model_specific_eos_and_missing_action(self):
        a = trial()["schema"]
        b = replace(a, ids=[10, 11, 8])
        c = replace(b, ids=[10, 11], done=False, action="")
        d = replace(c, ids=[10, 12], text="y")
        counts = agreement([(a, b), (a, c), (c, d)])
        self.assertEqual(counts["same_ids"], 0)
        self.assertEqual(counts["same_without_eos"], 2)
        self.assertEqual(counts["same_text"], 2)
        self.assertEqual(counts["both_parsed"], 1)
        self.assertEqual(counts["same_action"], 1)
        self.assertEqual(counts["same_action_share_of_parsed"], 1)
        self.assertEqual(counts["same_action_share_of_all"], 1 / 3)
        self.assertIsNone(agreement([(c, c)])["same_action_share_of_parsed"])
        self.assertEqual(agreement([(c, d)])["same_without_eos"], 0)

    def test_reject_unequal_input_or_token_mapping(self):
        for key, value in (
            ("prompt_sha", "other"),
            ("prompt_len", 1),
            ("block", 8),
            ("prefix_len", 2),
            ("schema", [10, 11, 20]),
        ):
            with (
                self.subTest(field=key),
                self.assertRaisesRegex(ValueError, "input mismatch"),
            ):
                common_k(feature(), feature() | {key: value})
        with self.assertRaisesRegex(ValueError, "K"):
            common_k(feature() | {"prefix_len": 1}, feature() | {"prefix_len": 1})
        with self.assertRaisesRegex(ValueError, "token mapping"):
            tables({}, {}, {"q35_4": {"sha256": "a"}, "q35_9": {"sha256": "b"}})

    def test_reject_missing_or_invalid_observation(self):
        small, large, features = example()
        large["q", 0]["schema"] = replace(large["q", 0]["schema"], accepted=3)
        with self.assertRaisesRegex(ValueError, "first S"):
            matrix(small, large, features, "graph_csv", 1)
        del large["q", 0]
        with self.assertRaisesRegex(ValueError, "paired grid"):
            matrix(small, large, features, "graph_csv", 1)
        with self.assertRaisesRegex(ValueError, "output exists"):
            main(None, None, None, Path(__file__))

    def test_all_five_pairs_and_eight_suites(self):
        grid, features = {}, {}
        for s in SUITES:
            row = trial(suite=s)
            grid[s] = {}
            for i in range(COUNTS[s]):
                uid = f"{s}-{i}"
                features[uid] = feature(uid, s)
                for r in (0, 1):
                    grid[s][uid, r] = row
        output = tables(
            dict.fromkeys(MODELS, grid),
            dict.fromkeys(MODELS, features),
            {m: {"sha256": "fixed"} for m in MODELS},
        )
        self.assertEqual(len(output), 5)
        self.assertEqual(sum(len(p["suites"]) for p in output.values()), 40)
        suites = output["q35_9_to_q35_27"]["suites"]
        self.assertEqual(suites["graph_csv"]["matrix"]["eq"]["eq"]["n"], 96)
        self.assertEqual(
            suites["bfcl"]["total"]["agreement"]["header"]["same_ids"], 1316
        )
        self.assertEqual(
            suites["graph_text"]["total"]["agreement"]["wrong"]["same_text"], 96
        )
