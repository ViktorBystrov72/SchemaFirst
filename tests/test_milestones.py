"""Artificial step records for testing without measured logs."""

from copy import deepcopy
import unittest

from cases import digest
from extract import summary
from milestones import (
    applied_summary,
    cell,
    checked_pairs,
    decompose,
    first_check,
    identity,
    pair,
    position,
)
from verify import trace


def event(method, lengths, *, k=2, ids=None, shift=0, eos_hit=False, fallback=False):
    """Each step after the anchor specifies how many IDs were emitted."""
    ids = ids if ids is not None else [10, 11, 12, 13, 14, 15, 99]
    schema = method == "schema"
    hint = [20 if fallback else 10, *([70] * k)] if schema else []
    log = [["prefill", [], [ids[0]], 0, 1, 0, 10 + shift]]
    offset = 1
    for index, n in enumerate(lengths):
        used = index == 0 and schema and not fallback
        hits = n - int(not (eos_hit and index == len(lengths) - 1))
        count = k if used else 4
        leaders = (ids[offset:] + [0] * 5)[: count + 1]
        offer = leaders[:hits] + [70] * (count - hits)
        if used:
            hint[1:] = offer
        log.append(
            [
                "schema" if used else "dflash",
                offer,
                leaders,
                hits,
                n,
                5,
                30 + 20 * index + 2 * shift,
            ]
        )
        offset += n
    return dict(
        model="q35_4",
        suite="bfcl",
        id="x",
        rep=0,
        method=method,
        slot=int(schema),
        block=5,
        prompt_sha="input",
        prompt_len=25,
        hint=hint,
        prefix_len=len(hint),
        log=log,
        done=True,
        ids=ids,
        ids_sha=digest(ids),
        text="test",
        ns=100 + 3 * shift,
        ready_ns=3,
        prepare_ns=2,
        number=0,
        base=3,
        peak=4,
    )


def example():
    return event("dflash", [2, 4], shift=5), event("schema", [3, 3])


def validated(d, s):
    f = dict(
        limit=96, prompt_len=25, prompt_sha="input", schema=s["hint"], control=s["hint"]
    )
    for e in (d, s):
        trace(e, f, dict(vocab=120, eos=[98, 99], block=5))
    return f


class Milestones(unittest.TestCase):
    def test_one_based_and_overshoot(self):
        d, s = example()
        validated(d, s)
        self.assertEqual(position(d, 1), (1, 1, 15))
        self.assertEqual(position(d, 3), (2, 3, 40))
        self.assertEqual(position(d, 4), (3, 7, 60))
        self.assertEqual(position(d, 7), (3, 7, 60))
        self.assertIsNone(position(d, 8))
        with self.assertRaises(ValueError):
            position(d, 0)
        r = pair(d, s)
        self.assertEqual((r["state"], r["k"], r["gain"]), ("lt", 2, 1))
        self.assertEqual(r["first"], [40, 30])
        self.assertEqual(r["check"], [25, 20])
        self.assertEqual(r["k1"]["step_d"], 2)
        self.assertEqual(r["k2"], r["star"])
        self.assertEqual(
            (r["star"]["p"], r["star"]["extra_d"], r["star"]["extra_s"]), (4, 3, 0)
        )
        t = applied_summary([r])["timing"]
        self.assertEqual(t["star"]["saved_ns"], 30)
        self.assertEqual(t["after"]["saved_ns"], -15)
        self.assertEqual(t["full"]["saved_ns"], 15)
        self.assertEqual(t["star"]["exact_s"]["share"], 1.0)

    def test_decomposition_all_classes_and_partial(self):
        for issued, label, room, beyond in [
            (2, "lt", 1, 0),
            (3, "eq", 0, 0),
            (4, "gt", 0, 1),
        ]:
            d = event("dflash", [issued, 6 - issued])
            s = event("schema", [2, 4])
            validated(d, s)
            r = pair(d, s)
            self.assertEqual(
                (r["state"], r["room"], r["beyond"], r["loss"]),
                (label, room, beyond, 1),
            )
            self.assertEqual(r["gain"], room - beyond - 1)
        with self.assertRaises(ValueError):
            decompose(2, 1, 3)

    def test_terminal_is_not_a_bonus(self):
        d = event("dflash", [2], ids=[10, 11, 99])
        s = event("schema", [2], ids=[10, 11, 99], eos_hit=True)
        validated(d, s)
        self.assertEqual(first_check(d), (1, 2, False))
        self.assertEqual(first_check(s), (2, 2, True))
        row = pair(d, s)
        self.assertTrue(row["accepted_eos_s"])
        self.assertEqual(row["star"]["p"], 3)
        self.assertIn("k1", row)
        self.assertNotIn("k2", row)
        t = applied_summary([row])["timing"]
        self.assertEqual(t["k2"]["coverage"], dict(n=0, denominator=1, share=0.0))
        self.assertIsNone(t["k2"]["saved_ms"])
        self.assertIsNone(t["tail"]["nonempty"]["same_both"]["share"])
        s["done"] = False
        with self.assertRaises(ValueError):
            first_check(s)

    def test_both_fixed_positions_missing(self):
        d = event("dflash", [1], ids=[10, 99])
        s = event("schema", [1], ids=[10, 99])
        validated(d, s)
        r = pair(d, s)
        self.assertNotIn("k1", r)
        self.assertNotIn("k2", r)
        self.assertEqual(r["star"]["p"], 2)

    def test_exclusion_priority_and_equal_ids_without_schema(self):
        stop = event("schema", [], ids=[99], fallback=True)
        self.assertEqual(
            pair(event("dflash", [], ids=[98]), stop)["state"], "different_anchor"
        )
        self.assertEqual(pair(event("dflash", [], ids=[99]), stop)["state"], "stop")
        d = event("dflash", [2, 4])
        s = event("schema", [2, 4], fallback=True)
        validated(d, s)
        row = pair(d, s)
        self.assertEqual(row["state"], "fallback")
        self.assertTrue(row["same_ids"])
        self.assertNotIn("star", row)
        self.assertIsNone(row["a_s"])

    def test_identical_length_different_terminal(self):
        d, s = example()
        s["ids"] = [*s["ids"][:-1], 98]
        s["ids_sha"] = digest(s["ids"])
        s["log"][-1][2][2] = 98
        validated(d, s)
        row = pair(d, s)
        self.assertFalse(row["same_ids"])
        self.assertEqual(row["gain"], 1)
        self.assertNotIn("star", row)

    def test_tail_checks_boundaries_and_offers_separately(self):
        d = event("dflash", [3, 3], shift=5)
        s = event("schema", [3, 3])
        validated(d, s)
        self.assertTrue(pair(d, s)["tail"]["same_both"])
        s["log"][-1][1][-1] = 77
        validated(d, s)
        tail = pair(d, s)["tail"]
        self.assertTrue(tail["same_boundaries"])
        self.assertFalse(tail["same_offers"])
        s = event("schema", [3, 1, 2])
        validated(d, s)
        self.assertFalse(pair(d, s)["tail"]["same_boundaries"])

    def test_repeats_are_distinct_and_denominators_are_explicit(self):
        d, s = example()
        a = pair(d, s)
        b = pair(event("dflash", [4, 2]), event("schema", [3, 3]))
        b["rep"] = 1
        c = pair(d, event("schema", [2, 4], fallback=True))
        c["id"] = "y"
        report = cell([b, c, a, dict(c, rep=1)])
        self.assertEqual(report["all"]["n"], 4)
        self.assertEqual(report["coverage"]["timing"]["share"], 0.5)
        self.assertEqual(report["class_share"]["lt"]["share"], 0.5)
        self.assertEqual(report["applied"]["accepted_d"]["share"], 0.5)
        self.assertEqual(report["applied"]["accepted_s"]["share"], 1)
        self.assertEqual(report["by_ad"]["lt"]["full"]["n"], 1)
        self.assertEqual(report["by_ad"]["gt"]["full"]["n"], 1)
        self.assertIsNone(report["by_ad"]["eq"]["full"]["saved_ms"])
        self.assertEqual(report["applied"]["mechanism"]["gain"], dict(total=0, mean=0))
        self.assertEqual(report["all"]["saved_ns"], 45)
        self.assertEqual(report, cell(reversed(report["pairs"])))
        for bad in ([a], [a, a], [a, b, dict(a, rep=2)], [a, dict(b, state="unknown")]):
            with self.assertRaises(ValueError):
                cell(bad)

    def test_inconsistent_pair_or_emission(self):
        d, s = example()
        for field, value in [
            ("id", "z"),
            ("rep", 1),
            ("prompt_sha", "other"),
            ("prefix_len", 4),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                pair(d, dict(s, **{field: value}))
        for index, value in [(0, "dflash"), (1, [10, 20]), (3, 3), (4, 2), (6, 1)]:
            copy = deepcopy(s)
            copy["log"][1][index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                pair(d, copy)

    def test_drift_and_missing_rows(self):
        d, s = example()
        f = validated(d, s)
        table = {identity(r): dict(summary(r, f), done=True) for r in (d, s)}
        self.assertEqual(
            list(checked_pairs([s, d], {"x": f}, dict(table))), [pair(d, s)]
        )
        for key in ("accepted", "ns", "done", "first_emitted", "text_sha"):
            bad = deepcopy(table)
            bad[identity(s)][key] = None
            with self.subTest(key=key), self.assertRaises(ValueError):
                list(checked_pairs([d, s], {"x": f}, bad))
        for bad in ([d], [d, s, s]):
            with self.assertRaises(ValueError):
                list(checked_pairs(bad, {"x": f}, dict(table)))


if __name__ == "__main__":
    unittest.main()
