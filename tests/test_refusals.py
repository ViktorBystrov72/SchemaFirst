"""Isolated CPU checks for first-position double rejections."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from assets import sha, write
from cases import digest
from extract import summary
import refusals as rf
from verify import commit, folder, save_block


def event(method="wrong"):
    ids = [1, 2, 9]
    offer = [9] if method == "wrong" else [4, 5]
    return dict(
        synthetic=True,
        method=method,
        id="example",
        model="test",
        suite="graph_csv",
        number=0,
        slot=1,
        rep=0,
        block=3,
        prefix_len=0 if method == "dflash" else len(offer) + 1,
        prompt_len=18,
        prepare_ns=2,
        ready_ns=8,
        base=1,
        peak=2,
        ns=90,
        done=True,
        text="",
        ids=ids,
        ids_sha=digest(ids),
        log=[
            ["prefill", [], [1], 0, 1, 0, 10],
            [method, offer, [2] + [6] * len(offer), 0, 1, 3, 30],
            ["dflash", [9, 7], [9, 3, 5], 1, 1, 3, 70],
        ],
    )


class RejectionTest(TestCase):
    def test_discarded_candidates_and_times(self):
        a, b = event("dflash"), event("wrong")
        a["log"][1][2][-1] = 7
        a["log"][0][-1] = 19
        a["log"][1][-1] = 34
        a["log"][2][-1] = 75
        a["ns"] = 88
        self.assertEqual(rf.compare(a, b), rf.Pair((9, -5, -6, -2, 0), frozenset()))
        self.assertEqual(rf.compare(b, a).delta, (-9, 5, 6, 2, 0))

    def test_no_double_rejection(self):
        a, b = event(), event("schema")
        self.assertEqual(rf.compare(a, b).differences, frozenset())
        b["log"][1][0] = "dflash"
        self.assertIsNone(rf.compare(a, b).differences)
        b["log"][1][0] = "schema"
        a["log"][1][3] = 1
        self.assertIsNone(rf.compare(a, b).differences)
        a["log"] = a["log"][:1]
        a["ids"] = [9]
        self.assertEqual(rf.segments(a), (10, 0, 80, 90, 1))
        self.assertEqual(rf.compare(a, b), rf.Pair((0, -20, 20, 0, -2), None))

    def test_tail_fields_except_time(self):
        a = event("dflash")
        for field, replacement in enumerate(("schema", [9, 8], [9, 3, 7], 0, 2, 2)):
            with self.subTest(field=field):
                b = event()
                b["log"][2][field] = replacement
                self.assertEqual(rf.compare(a, b).differences, {"tail"})

    def test_mismatches_can_overlap(self):
        a, b = event(), event("schema")
        b["ids"] = [7, 6]
        b["log"][0][2][0] = 7
        b["log"][1][2][0] = 6
        b["log"][1][4:6] = [2, 4]
        b["log"].pop()
        b["done"] = False
        self.assertEqual(rf.compare(a, b).differences, set(rf.MISMATCHES))


def pair(ms, differences=frozenset()):
    return rf.Pair(
        (ms * 100000, ms * 250000, ms * 650000, ms * 1000000, ms), differences
    )


class IntervalsTest(TestCase):
    def test_pairs_are_counted_before_both_repeats_filter(self):
        miss = frozenset(("tail", "ids"))
        pairs = [
            [pair(0), pair(-2)],
            [pair(4, miss), pair(6, miss)],
            [pair(200), pair(-50, None)],
            [pair(8, None), pair(12, None)],
        ]
        draws = np.array(
            [[4, 0, 0, 0], [0, 4, 0, 0], [0, 0, 4, 0], [1, 2, 0, 1], [2, 0, 0, 2]],
            dtype=float,
        )
        cell = rf.contrast(pairs, draws)
        for key, counts, mean in (
            ("all", (8, 4, 5, 2, 5), 22.25),
            ("rejected", (5, 2, 3, 1, 4), 2),
            ("matched", (3, 1, 1, 0, 3), -1),
        ):
            item = cell[key]
            self.assertEqual(
                tuple(
                    item[k]
                    for k in (
                        "pairs",
                        "questions",
                        "faster_pairs",
                        "faster_both",
                        "draws",
                    )
                ),
                counts,
            )
            for name, ratio in zip(rf.FIELDS, (0.1, 0.25, 0.65, 1.0, 1.0), strict=True):
                self.assertAlmostEqual(item[name]["estimate"], ratio * mean)
        self.assertEqual(
            cell["mismatches"], {k: (2 if k in miss else 0) for k in rf.MISMATCHES}
        )
        self.assertAlmostEqual(cell["rejected"]["saved_ms"]["low"], -1)
        self.assertAlmostEqual(cell["rejected"]["saved_ms"]["high"], 4.85)
        self.assertEqual(
            cell["matched"]["saved_ms"], dict(estimate=-1, low=None, high=None)
        )

    def test_no_complete_questions(self):
        pairs = [[pair(1), pair(0, None)], [pair(1, None), pair(2, None)]]
        cell = rf.contrast(pairs, np.array([[1.0, 1.0]]))
        for key in ("rejected", "matched"):
            self.assertEqual(cell[key]["pairs"], 1)
            self.assertEqual(cell[key]["faster_pairs"], 1)
            self.assertEqual(cell[key]["questions"], 0)
            self.assertEqual(cell[key]["draws"], 0)
            self.assertTrue(all(cell[key][f] is None for f in rf.FIELDS))

    def test_missing_repetition_or_broken_partition(self):
        with self.assertRaises(ValueError):
            rf.contrast([[pair(0)]], np.ones((1, 1)))
        with self.assertRaises(ValueError):
            rf.contrast([[pair(0), rf.Pair((1, 2, 3, 9, 0), None)]], np.ones((1, 1)))

    def test_pcg64_reuses_full_group_draws(self):
        cases = {}
        cells = {}
        for suite in ("graph_csv", "sql_variable"):
            groups = [f"{suite}-{i}" for i in range(48)]
            cases.update(
                {g: SimpleNamespace(suite=suite, group=g) for g in reversed(groups)}
            )
            cells["one", suite] = {
                (g, r): {
                    k: pair(i + r, frozenset() if i < 3 else None) for k in rf.CONTRASTS
                }
                for i, g in enumerate(sorted(groups))
                for r in (0, 1)
            }
        with (
            patch.object(rf, "MODELS", ("one",)),
            patch.object(rf, "FORMATS", ("graph_csv", "sql_variable")),
        ):
            result = rf.estimates(cells, cases)["one"]
        for suite, seed in (("graph_csv", 886307), ("sql_variable", 886308)):
            selected = np.random.Generator(np.random.PCG64(seed)).integers(
                48, size=(20000, 48)
            )
            keep = selected < 3
            n = keep.sum(axis=1)
            means = (selected * keep).sum(axis=1)[n > 0] / n[n > 0] + 0.5
            expected = np.quantile(means, [0.025, 0.975])
            item = result[suite]["D-R"]["matched"]
            self.assertEqual(item["draws"], len(means))
            self.assertEqual(item["saved_ms"]["estimate"], 1.5)
            np.testing.assert_allclose(
                [item["saved_ms"][k] for k in ("low", "high")], expected
            )
            self.assertEqual(item, result[suite]["R-S"]["matched"])


class IntegrityTest(TestCase):
    def test_assignment_and_every_counter(self):
        e = event()
        feature = dict(schema=[1, 2], control=[1, 9])
        row = summary(e, feature) | dict(done=e["done"])
        rf.check_row(e, feature, row, True)
        for key in row:
            with self.subTest(field=key), self.assertRaises(ValueError):
                rf.check_row(e, feature, row | {key: None}, True)
        with self.assertRaises(ValueError):
            rf.check_row(e, feature, row, False)
        with self.assertRaises(ValueError):
            rf.check_row(e, feature, row | dict(accepted=False), True)

    def test_duplicate_assignment(self):
        cases = {"x": SimpleNamespace(suite="graph_csv")}
        data = [dict(id="x", model="one", rep=1, method="wrong", suite="graph_csv")] * 2
        with (
            patch.object(rf, "rows", return_value=data),
            self.assertRaisesRegex(ValueError, "duplicate"),
        ):
            rf.registry(None, cases)

    def test_wrong_block_in_manifest(self):
        plan = dict(model="one", suite="graph_csv", phase=0, number=0, first=[])
        config = dict(block=16, eos=[9])
        hw = dict(models={"one": dict(width=16, eos=[9])})
        record = plan | dict(number=1, events=0)
        with (
            patch.object(rf, "MODELS", ("one",)),
            patch.object(rf, "inputs", return_value=({}, {}, [plan], config)),
        ):
            with self.assertRaisesRegex(ValueError, "block manifest"):
                rf.collect(None, iter([record]), {}, {}, {}, hw, True)


class AttemptTest(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.raw = Path(scratch.name) / "raw"
        self.plan = dict(model="test", number=4, phase=1, suite="graph_csv", first=[])
        self.meta = dict(pin="p", guard="g", forecast="2026-01-01T00:00:00+00:00")
        self.machine = dict(hardware="synthetic")
        self.dest = folder(self.raw, self.plan) / "try-001"
        self.dest.mkdir(parents=True)
        a, b = "2026-01-02T00:00:00+00:00", "2026-01-02T00:00:01+00:00"
        write(
            self.dest / "begin.json",
            dict(
                model="test",
                number=4,
                phase=1,
                pin="p",
                guard="g",
                synthetic=True,
                machine=self.machine,
                block=digest(self.plan),
                before=dict(utc=a),
            ),
        )
        write(
            self.dest / "end.json",
            dict(after=dict(utc=b), wall=1, events=96, synthetic=True),
        )
        save_block(self.dest / "events.jsonl.gz", [dict(ns=10)] * 96)
        commit(self.dest, self.plan, "p")
        self.record = dict(
            attempt=self.dest.name,
            sha256=sha(self.dest / "accepted.json"),
            start=a,
            end=b,
            events=96,
            duration_s=1,
        )

    def read(self):
        return rf.read_block(
            self.raw, self.plan, self.record, self.meta, self.machine, True
        )

    def test_attempt_metadata(self):
        self.assertEqual(len(self.read()), 96)
        for key in self.record:
            original = self.record[key]
            self.record[key] = None
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.read()
            self.record[key] = original
        self.meta["guard"] = "other"
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.read()

    def test_second_attempt(self):
        duplicate = self.dest.parent / "try-002"
        duplicate.mkdir()
        (duplicate / "accepted.json").write_bytes(
            (self.dest / "accepted.json").read_bytes()
        )
        with self.assertRaisesRegex(ValueError, "more than one"):
            self.read()

    def test_explicit_raw_directory_alias(self):
        alias = self.raw.parent / "alias"
        alias.symlink_to(self.raw, target_is_directory=True)
        self.raw = alias
        self.assertEqual(len(self.read()), 96)

    def test_file_substitution(self):
        for name in ("events.jsonl.gz", "begin.json", "end.json", "accepted.json"):
            file = self.dest / name
            data = file.read_bytes()
            file.write_bytes(data + b" ")
            with self.subTest(file=name), self.assertRaises(ValueError):
                self.read()
            file.write_bytes(data)

    def test_symbolic_link(self):
        file = self.dest / "events.jsonl.gz"
        linked = self.dest / "other.gz"
        file.rename(linked)
        file.symlink_to(linked)
        with self.assertRaisesRegex(ValueError, "linked"):
            self.read()
