"""Synthetic checks without experiment logs, forecasts or references."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer, decoders, models

from cases import digest
import spans


def tokenizer(parts):
    vocabulary = {part: i for i, part in enumerate(("<stop>", *parts))}
    assert len(vocabulary) == len(parts) + 1
    tok = Tokenizer(models.WordLevel(vocabulary))
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens(["<stop>"])
    return tok


def event(parts, counts=None, finished=True):
    ids = list(range(1, len(parts) + 1)) + ([0] if finished else [])
    counts = counts or [1] * len(ids)
    return dict(
        ids=ids,
        done=finished,
        text="".join(parts),
        ready_ns=10,
        ns=300,
        log=[["ar", [], [], 0, n, 1, 20 + 10 * i] for i, n in enumerate(counts)],
    )


class Parsing(unittest.TestCase):
    def test_exact_offsets(self):
        data = {"nested": ["}", {"arguments": {"\u041f": '{"a": 7}'}}], "q": [2, 1]}
        value = json.dumps(data, ensure_ascii=False)
        for header, ending in [
            (
                ' \t{"name":"\u043f\u0440\u0438\u043c\u0435\u0440","\u0061rguments" : \n',
                "  }\r\n",
            ),
            (r'{"\u0061rguments":', ', "name":"\u0433\u043e\u0440\u043e\u0434"}'),
            (r'{"name":"{\"arguments\":{}}","arguments": ', "}"),
        ]:
            text = header + value + ending
            self.assertEqual(
                spans.locations(text), (len(header) + 1, len(header + value))
            )

    def test_reject_mixed_empty_duplicate_or_non_finite(self):
        good = '{"name":"q","arguments":{}}'
        for text in [
            "",
            good + good,
            "prefix" + good,
            good + " trailing",
            good[:-1],
            '{"name":"q","arguments":[]}',
            '{"name":"q","arguments":"{}"}',
            '{"name":"q","arguments":{},"debug":true}',
            '{"name":"q","arguments":{},"arguments":{}}',
            r'{"name":"q","arguments":{},"\u0061rguments":{}}',
            '{"name":"q","arguments":{"x":1,"x":2}}',
            '{"name":"q","arguments":{"nested":{"x":1,"x":1}}}',
            '{"name":"q","arguments":{"v":Infinity}}',
            '{"name":"q","arguments":{"v":1e999}}',
            r'{"name":"q","arguments":{"s":"\ud800"}}',
            '{"name":"   ","arguments":{}}',
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                spans.locations(text)

    def test_braces_mixed_with_other_characters(self):
        parts = [
            '{"name":"q","arguments"',
            ': {"',
            '\u0442\u0435\u043a\u0441\u0442":"}"',
            "}}",
        ]
        row = event(parts, [1, 2, 2])
        t = spans.timing(tokenizer(parts), row, [0], {})
        self.assertEqual(t.status, "ok")
        self.assertEqual(t.opening, spans.Mark(len(parts[0]) + 3, 2, 2, 30, True))
        self.assertEqual(t.closing, spans.Mark(len(row["text"]) - 1, 4, 3, 40, True))
        self.assertEqual(t.times(False), (30, 10, 260, 40, 300))
        self.assertFalse(t.zero)

    def test_separate_tokens_same_step_and_per_attempt_times(self):
        parts = ['{"arguments":', "{", '"x":1', "}", ',"name":"q"}']
        tok = tokenizer(parts)
        cache = {}
        single = spans.timing(tok, event(parts), [0], cache)
        paired = spans.timing(tok, event(parts, [1, 4, 1]), [0], cache)
        self.assertEqual(single.ids, paired.ids)
        self.assertEqual(len(cache), 1)
        self.assertFalse(single.zero)
        self.assertTrue(paired.zero)
        self.assertEqual(single.times(False), (30, 20, 250, 50, 300))
        self.assertEqual(paired.times(False), (30, 0, 270, 30, 300))
        self.assertFalse(paired.opening.shared or paired.closing.shared)

    def test_multibyte_character_across_ids(self):
        parts = [
            '{"name":"',
            "<0xD0>",
            "<0xAF>",
            '", "arguments":',
            "{",
            '"x":1',
            "}",
            "} ",
        ]
        tok = tokenizer(parts)
        tok.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
        row = event(parts)
        row["text"] = '{"name":"\u042f", "arguments":{"x":1}} '
        t = spans.timing(tok, row, [0], {})
        self.assertEqual(t.opening, spans.Mark(26, 5, 5, 60, False))
        self.assertEqual(t.closing, spans.Mark(32, 7, 7, 80, False))

    def test_same_token(self):
        parts = ['{"name":"q"', ', "arguments": {}}']
        t = spans.timing(tokenizer(parts), event(parts), {0}, {})
        self.assertTrue(t.zero)
        self.assertEqual(t.opening.token, t.closing.token)
        self.assertEqual(t.opening.char + 1, t.closing.char)
        self.assertTrue(t.opening.shared and t.closing.shared)

    def test_retraction_is_ambiguous(self):
        class Retracting:
            @staticmethod
            def id_to_token(i):
                return str(i)

            @staticmethod
            def decode(ids, *, skip_special_tokens):
                assert not skip_special_tokens
                return ["", '{"arguments":{', '{"arg', '{"arguments":{},"name":"f"}'][
                    len(ids)
                ]

        row = event(['{"arguments":{', "}", ',"name":"f"}'])
        t = spans.timing(Retracting(), row, [0], {})
        self.assertEqual(t.status, "ambiguous")
        self.assertIsNone(t.opening)

    def test_nonempty_unfinished_and_bad_syntax(self):
        parts = ['{"name":"q"', ',"arguments":{}}']
        row = event(parts, finished=False)
        self.assertEqual(
            spans.timing(tokenizer(parts), row, {0}, {}).status, "unfinished"
        )
        bad = ["bad"]
        self.assertEqual(
            spans.timing(tokenizer(bad), event(bad), {0}, {}).status, "malformed"
        )
        self.assertEqual(
            spans.timing(tokenizer([]), event([]), {0}, {}).status, "malformed"
        )

    def test_event_errors_abort(self):
        parts = ['{"name":"q"', ',"arguments":{}}']
        for row in [
            event(parts, [1, 1]),
            event(parts, [2, 0, 1]),
            dict(event(parts), ready_ns=20),
            dict(event(parts), ns=39),
            dict(event(parts), done=False),
            dict(event(parts), ids=[1, 0, 2]),
            dict(event(parts), text=" " + "".join(parts)),
        ]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                spans.timing(tokenizer(parts), row, {0}, {})


def trial(n, zero=False):
    return spans.Trial(
        (1, 2, 3, 0),
        n * 10**6,
        "ok",
        spans.Mark(4, 2, 2, n * 250_000, True),
        spans.Mark(14, 3, 2 if zero else 3, n * (250_000 if zero else 750_000), False),
    )


def six(n):
    return {
        (m, r): trial(n + 5 * (3 - i) + r)
        for i, m in enumerate(spans.METHODS)
        for r in (0, 1)
    }


class CohortTests(unittest.TestCase):
    def test_complete_partition(self):
        grid = {str(i): six(20) for i in range(6)}
        for i, cause in enumerate(["unfinished", "malformed", "ambiguous"]):
            grid[str(i)]["ar", 0] = spans.Trial((3, 0), 40 * 10**6, cause)
        grid["3"]["ar", 0] = replace(trial(40, True), ids=(1, 3, 2, 0))
        grid["4"]["schema", 1] = trial(25, True)
        report, reasons, chosen = spans.cohorts(grid)
        self.assertEqual(list(reasons.values()), [*spans.EXCLUDED, "kept", "kept"])
        self.assertEqual(report["overlap"]["different_ids"]["n"], 4)
        self.assertEqual(report["exclusive"]["different_ids"]["n"], 1)
        self.assertEqual(report["zero_questions"]["share"], 0.5)
        self.assertEqual(report["methods"]["schema"]["zero"]["share"], 0.25)
        self.assertEqual(report["methods"]["ar"]["zero_located"]["share"], 1 / 9)
        self.assertEqual(report["methods"]["ar"]["zero"]["share"], 0)
        self.assertEqual(chosen["common"], ["4", "5"])
        self.assertEqual(chosen["positive"], ["5"])
        self.assertEqual(chosen["with_zero"], ["4"])
        del grid["2"]["dflash", 1]
        with self.assertRaises(ValueError):
            spans.cohorts(grid)

    def test_equal_question_weights_and_all_original_groups(self):
        # Compare with explicit repetition of every question in a selected
        # group. Group 'c' is absent from this subset.
        grid = {str(i): six(23 * i + 8) for i in range(4)}
        grid["0"]["schema", 0] = trial(60, True)
        grid["1"]["ar", 1] = trial(142)
        grid["2"]["dflash", 0] = trial(111)
        labels = {"0": "a", "1": "a", "2": "b", "3": "c"}
        keep = ["0", "1", "2"]
        draws = 759
        weights = spans._draws(3, draws=draws)
        got = spans.summarize(grid, labels, keep, weights)
        seq = np.random.default_rng(spans.SEED).integers(0, 3, (draws, 3))
        self.assertTrue(
            np.array_equal(
                weights, np.array([np.bincount(x, minlength=3) for x in seq])
            )
        )
        samples = [
            [u for i in sample for u in keep if labels[u] == "abc"[i]] for sample in seq
        ]
        samples = [s for s in samples if s]
        self.assertEqual(got["valid_draws"], len(samples))
        self.assertLess(len(samples), draws)
        self.assertEqual((got["groups"], got["n"]), (2, 3))
        for a, b in [("dflash", "schema"), ("ar", "dflash")]:

            def diff(which):
                rows = [
                    [
                        x - y
                        for x, y in zip(
                            grid[u][a, r].times(False), grid[u][b, r].times(False)
                        )
                    ]
                    for u in which
                    for r in (0, 1)
                ]
                return np.mean(rows, axis=0) / 1e6

            point = diff(keep)
            ci = np.percentile([diff(s) for s in samples], [2.5, 97.5], axis=0)
            for j, k in enumerate(spans.FIELDS):
                data = got["pairs"][a + "__" + b][k]
                self.assertAlmostEqual(data["saved_ms"], point[j])
                np.testing.assert_allclose(data["ci"], ci[:, j], rtol=0, atol=1e-12)

    def test_sparse_and_unconditional(self):
        grid = {"u": six(15), "v": six(20)}
        grid["v"]["schema", 0] = spans.Trial((4, 0), 22_000_000, "malformed")
        groups = {"u": "first", "v": "last"}
        weights = spans._draws(2, draws=25)
        got = spans.summarize(grid, groups, [], weights)
        self.assertEqual((got["n"], got["valid_draws"], got["pairs"]), (0, 0, {}))
        one = spans.summarize(grid, groups, ["u"], weights)
        self.assertIsNone(one["pairs"]["dflash__schema"]["span"]["ci"])
        miss = spans.summarize(grid, groups, ["u"], np.asarray([[0, 2]]))
        self.assertEqual(miss["valid_draws"], 0)
        self.assertIsNone(miss["pairs"]["dflash__schema"]["span"]["ci"])
        full = spans.summarize(grid, groups, ["u", "v"], weights, full_only=True)
        self.assertEqual(set(full["methods"]["ar"]), {"full"})
        self.assertEqual(full["methods"]["schema"]["full"], (20 + 21 + 22 + 26) / 4)
        self.assertEqual(full["valid_draws"], 25)

    def test_invariants(self):
        with self.assertRaises(ValueError):
            spans._identities(np.array([[2, 1, 3, 3, 7]]))
        with self.assertRaises(ValueError):
            spans._identities(np.array([[2, 2, 3, 3, 6]]))
        with self.assertRaises(ValueError):
            spans._draws(0)


def synthetic_block(model, number):
    """Synthetic block matching the full experiment slot count."""
    first = [
        [str(uid), m]
        for uid in range(12 * number, min(12 * number + 12, 658))
        for m in (*spans.METHODS, "header")
    ]
    return dict(number=number, first=first, suite="bfcl", model=model, phase=0)


def synthetic_events(block, parts):
    from plan import slots

    template = dict(
        model=block["model"],
        suite="bfcl",
        number=block["number"],
        prepare_ns=1,
        ready_ns=2,
        base=1,
        peak=2,
        prompt_len=1,
        prompt_sha="input",
        text="".join(parts),
        block=3,
        ids=[1, 2, 3, 0],
        done=True,
        ids_sha=digest([1, 2, 3, 0]),
        ns=100,
    )
    events = []
    for uid, method, rep, slot in slots(block):
        hint = [1, 2, 3] if method in ("header", "schema") else []
        log = [["prefill", [], [1], 0, 1, 0, 10]]
        if method == "ar":
            log.extend(
                [["ar", [], [v], 0, 1, 1, 20 + i * 10] for i, v in enumerate((2, 3, 0))]
            )
        else:
            log.append([method, [2, 3], [2, 3, 0], 2, 3, 3, 25])
        events.append(
            dict(
                **template,
                id=uid,
                method=method,
                rep=rep,
                slot=slot,
                hint=hint,
                prefix_len=len(hint),
                log=log,
            )
        )
    return events


class SyntheticRun(unittest.TestCase):
    def test_tokenizer_hash(self):
        tok = tokenizer(["abc"])
        raw = tok.to_str().encode()
        meta = {
            "files": {
                "target/tokenizer.json": {
                    "bytes": len(raw),
                    "sha256": sha256(raw).hexdigest(),
                }
            }
        }
        with patch.object(Path, "read_bytes", return_value=raw):
            restored = spans._tokenizer(Path("fake"), meta)
        self.assertEqual(restored.id_to_token(1), "abc")
        with (
            patch.object(Path, "read_bytes", return_value=raw + b" "),
            self.assertRaises(ValueError),
        ):
            spans._tokenizer(Path("fake"), meta)

    def test_all_55_synthetic_blocks(self):
        model = "synthetic"
        parts = ['{"name":"q",', '"arguments": {', '"x":1}}']
        tok = tokenizer(parts)
        blocks = [synthetic_block(model, i) for i in range(55)]
        groups = {
            str(i): SimpleNamespace(suite="bfcl", group=str(i % 550))
            for i in range(658)
        }
        feature = {
            "limit": 96,
            "prompt_sha": "input",
            "prompt_len": 1,
            "schema": [1, 2, 3],
            "control": [1, 2, 3],
        }
        inputs = (
            {},
            dict.fromkeys(groups, feature),
            blocks,
            dict(eos=[0], vocab=4, block=3),
        )
        clock = "2026-12-29T01:00:00+00:00"
        forecast = "2026-12-29T02:00:00+00:00"
        info = {
            "utc": clock,
            "models": {model: {"pilots": {"pair": {"environment": "test"}}}},
        }

        def read(path):
            if path == spans.PIN:
                return info
            if path.name == "forecast.json":
                return {"utc": forecast}
            b = blocks[int(path.parent.name[-3:])]
            if path.name == "begin.json":
                return dict(
                    machine="test",
                    model=model,
                    pin="pin",
                    phase=0,
                    number=b["number"],
                    block=digest(b),
                    guard=None,
                    before=dict(utc=clock),
                )
            self.assertEqual(path.name, "end.json")
            return dict(events=len(b["first"]) * 2, wall=1, after=dict(utc=clock))

        def load(path):
            return synthetic_events(blocks[int(path.parent.name[-3:])], parts)

        weights = spans._draws(550, draws=5)
        with (
            patch.object(spans, "verify", return_value="pin"),
            patch.object(spans, "check_seal", return_value="seal"),
            patch.object(spans, "inputs", return_value=inputs),
            patch.object(spans, "MODELS", (model,)),
            patch.object(spans, "layout", return_value=groups),
            patch.object(spans, "read", side_effect=read),
            patch.object(spans, "_tokenizer", return_value=tok),
            patch.object(spans, "_draws", return_value=weights),
            patch.object(spans, "sha", return_value="hash"),
            patch.object(spans, "committed", side_effect=lambda loc, *args: loc),
            patch.object(spans, "load_block", side_effect=load),
        ):
            result, rows = spans.run(
                Path("raw-demo"), None, Path("tokenizers-demo"), True
            )
        report = result["results"][model]
        self.assertEqual(len(rows), 3948)
        self.assertEqual(report["common"]["n"], 658)
        self.assertEqual(report["positive"]["n"], 0)
        self.assertEqual(report["with_zero"]["n"], 658)
        self.assertEqual(report["coverage"]["methods"]["schema"]["zero"]["n"], 1316)
        self.assertEqual(report["coverage"]["methods"]["ar"]["zero"]["n"], 0)
        self.assertEqual(rows[0]["open_ns"], 20)
        self.assertEqual(rows[0]["close_ns"], 30)
        self.assertEqual(rows[2]["close_ns"], 25)
        self.assertEqual(rows[0]["ids_sha"], digest([1, 2, 3, 0]))
        self.assertEqual(
            report["common"]["pairs"]["ar__dflash"]["span"]["saved_ms"], 0.00001
        )
        json.dumps(result, allow_nan=False)
