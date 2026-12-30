"""Synthetic events only. No experiment inputs or results."""

import unittest

from mechanism import analyze


def example(
    uid="a",
    suite="bfcl",
    *,
    model="q35_4",
    d=(6, 1, 12),
    s=(4, 5, 10),
    h=(5, 2, 11),
    agree=True,
    same=False,
    r_hits=0,
    stop=False,
):
    """Each arm specifies pass count, accepted prefix length and total time in ms."""
    bfcl = suite == "bfcl"
    width = 10 if model == "llama_8" else 16
    methods = ("ar", "dflash", "schema", "header" if bfcl else "wrong")
    assignments = [(9, 0, 21), d, s, h if bfcl else (2 if r_hits else 6, r_hits, 13)]
    for rep in (0, 1):
        for slot, (method, config) in enumerate(zip(methods, assignments, strict=True)):
            rounds, hits, ms = config
            prefix = (0, 0, 6, 3 if bfcl and not same else 6)[slot]
            first, length = method, 9
            if not agree and method in ("header", "schema"):
                first, (rounds, hits, _) = "dflash", d
            if method == "wrong" and hits:
                length = 2
            if stop:
                first, length, rounds, hits = "stop", 1, 1, 0
            offered = {"ar": 0, "stop": 0, "dflash": width - 1}.get(first, prefix - 1)
            ms_ns = int(ms * 1_000_000)
            yield dict(
                model=model,
                suite=suite,
                id=f"{suite}-{uid}",
                method=method,
                rep=rep,
                number=1,
                slot=slot if rep == 0 else 3 - slot,
                prompt_len=24,
                prefix_len=prefix,
                block=width,
                agree=agree,
                same_hint=same,
                length=length,
                rounds=rounds,
                first=first,
                offered=offered,
                accepted=hits,
                first_emitted=0 if stop else 1 if length == 2 else hits + 1,
                total_accepted=length - rounds + int(length == 2),
                target_nodes=(rounds - 1) * (1 if method == "ar" else width),
                drafts=0
                if stop or method == "ar"
                else rounds - 1 - int(first != "dflash"),
                ns=ms_ns,
                prepare_ns=500,
                ready_ns=1_000_000 + slot,
                prefill_ns=2_000_000,
                first_ns=2_000_000 if stop else 3_000_000,
                last_ns=2_000_000
                if stop
                else 3_000_000
                if rounds == 2
                else ms_ns - 100,
                done=True,
                ids_sha=str(length),
                text_sha=str(length),
                strict=length == 9,
                action="valid" if length == 9 else "",
            )


def report(rows, n=1, suite="bfcl"):
    return analyze(rows, ("q35_4",), {suite: n})["models"]["q35_4"][suite]


class Mechanism(unittest.TestCase):
    def test_symmetric_decomposition_and_public_clock(self):
        r = report(example())["D-S"]["all"]["total"]
        self.assertEqual(r["questions"], 1)
        self.assertEqual(r["pairs"], 2)
        self.assertEqual(r["x_price_ms"], 2)
        self.assertEqual(r["y_price_ms"], 2.5)
        self.assertEqual(r["count_ms"], 4.5)
        self.assertEqual(r["price_ms"], -2.5)
        self.assertAlmostEqual(r["ready_ms"], -0.000001)
        self.assertAlmostEqual(r["prefill_ms"], 0.000001)
        self.assertEqual(r["rest_ms"], r["saving_ms"])
        self.assertEqual(r["saving_ms"], 2)
        self.assertEqual(r["gain"], 4)

    def test_extra_positions_and_costly_reductions(self):
        rows = [
            *example("A", s=(4, 5, 13)),
            *example("B", d=(5, 2, 20), s=(5, 3, 14)),
            *example("C", d=(4, 2, 19), s=(5, 3, 18)),
            *example("D", agree=False),
        ]
        t = report(rows, 4)["D-S"]["all"]
        self.assertEqual(t["total"]["longer_pairs"], 6)
        self.assertEqual(t["total"]["extra_positions"], 12)
        self.assertEqual(t["total"]["extra_on_fewer"], 8)
        self.assertEqual(t["total"]["longer_fewer_pairs"], 2)
        self.assertEqual(t["total"]["longer_fewer_slower_pairs"], 2)
        self.assertEqual(t["by_acceptance"]["fallback"]["questions"], 1)
        self.assertEqual(t["by_acceptance"]["more"]["slower_questions"], 1)
        self.assertEqual(t["longer_by_rounds"]["fewer"]["saving_ms"], -1)
        self.assertEqual(t["longer_by_rounds"]["fewer"]["contribution_ms"], -0.25)
        self.assertEqual(t["longer_by_rounds"]["same"]["contribution_ms"], 1.5)
        self.assertEqual(t["longer_by_rounds"]["more"]["contribution_ms"], 0.25)
        self.assertEqual(t["longer_by_positions"]["1"]["pairs"], 4)
        self.assertEqual(t["longer_by_positions"]["4"]["slower_questions"], 1)
        self.assertEqual(t["total"]["contribution_ms"], 2)
        self.assertEqual(report(reversed(rows), 4)["D-S"]["all"], t)

    def test_equal_header_fallback_and_declined_extension(self):
        rows = [
            *example("A", same=True, h=(4, 5, 11)),
            *example("B", agree=False),
            *example("C", s=(5, 2, 12)),
            *example("D", s=(6, 1, 13)),
            *example("E"),
        ]
        t = report(rows, 5)
        self.assertEqual(t["same_hint"]["pairs"], 2)
        self.assertFalse(any(t["same_hint"]["differences"].values()))
        self.assertEqual(t["fallback"]["pairs"], 2)
        self.assertFalse(any(t["header_fallback"]["differences"].values()))
        self.assertEqual(t["D-H"]["applicable"]["questions"], 4)
        h = t["H-S"]["all"]["by_control"]
        self.assertEqual(
            set(h),
            {
                "inside_header",
                "past_header",
                "end_header",
                "same_hint",
                "not_both_used",
            },
        )
        self.assertEqual(h["past_header"]["gain"], 3)

    def test_forced_refusal_and_actual_eos_or_no_check(self):
        for suite in ("graph_csv", "sql_variable"):
            rows = [
                *example("A", suite, agree=False),
                *example("B", suite, r_hits=1),
                *example("C", suite, stop=True, agree=False),
                *example("D", suite),
            ]
            t = report(rows, 4, suite)
            self.assertEqual(t["D-R"]["applicable"]["questions"], 2)
            self.assertEqual(t["D-R"]["rejected"]["questions"], 1)
            self.assertEqual(t["R-S"]["rejected_ids"]["questions"], 1)
            self.assertEqual(t["R-S"]["both_rejected"]["questions"], 0)
            self.assertEqual(t["D-R"]["all"]["by_control"]["rejected_eos"]["pairs"], 4)
            self.assertEqual(t["R-S"]["all"]["by_control"]["accepted_eos"]["pairs"], 2)
            self.assertEqual(t["R-S"]["all"]["by_acceptance"]["no_check"]["pairs"], 2)
            self.assertEqual(t["D-S"]["common_ids"]["questions"], 3)
            self.assertEqual(t["D-S"]["same_ids"]["total"]["questions"], 4)
            self.assertEqual(t["R-S"]["same_ids"]["total"]["questions"], 3)
            self.assertEqual(t["D-R"]["other_ids"]["strict_loss_pairs"], 2)
            self.assertEqual(t["D-R"]["other_ids"]["contribution_ms"], -0.25)
            self.assertEqual(t["R-S"]["all"]["total"]["saving_ms"], 3)

    def test_same_rejection_is_separate_from_fallback(self):
        suite = "graph_dot"
        rows = [*example("A", suite, s=(6, 0, 11)), *example("B", suite, agree=False)]
        t = report(rows, 2, suite)
        self.assertEqual(t["R-S"]["both_rejected"]["saving_ms"], 2)
        self.assertEqual(t["R-S"]["both_rejected"]["contribution_ms"], 1)
        self.assertEqual(t["D-R"]["both_rejected"]["questions"], 1)

    def test_inconsistent_replicates_remain_visible(self):
        rows = list(example())
        for row in rows:
            if row["rep"] == 1:
                row["ids_sha"] = "different"
                if row["method"] == "schema":
                    row.update(accepted=1, first_emitted=2)
        ds = report(rows)["D-S"]
        self.assertEqual(ds["same_ids"]["total"]["questions"], 0)
        self.assertNotIn("saving_ms", ds["same_ids"]["total"])
        self.assertEqual(ds["all"]["total"]["same_ids_pairs"], 2)
        self.assertEqual(ds["all"]["total"]["longer_pairs"], 1)
        self.assertEqual(ds["all"]["by_acceptance"]["mixed"]["questions"], 1)
        self.assertEqual(ds["other_ids"]["questions"], 1)

    def test_missing_duplicate_wrong_order_or_impossible_trajectory(self):
        rows = list(example())
        for bad in (rows[:-1], [*rows, rows[0]]):
            with self.assertRaises(ValueError):
                report(bad)
        for changes in [
            dict(slot=1),
            dict(agree=False),
            dict(prefix_len=5),
            dict(rounds=1),
            dict(accepted=6),
            dict(drafts=0),
            dict(ready_ns=20_000_000),
            dict(done=False),
            dict(action="other"),
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bad = list(example())
                bad[2].update(changes)
                report(bad)
        bad = list(example(suite="graph_text"))
        bad[3].update(accepted=1, first_emitted=2)
        with self.assertRaisesRegex(ValueError, "accepted EOS"):
            report(bad, suite="graph_text")

    def test_models_must_use_the_same_questions(self):
        with self.assertRaisesRegex(ValueError, "missing question"):
            analyze(
                [*example("A"), *example("B", model="llama_8")],
                ("q35_4", "llama_8"),
                {"bfcl": 1},
            )
