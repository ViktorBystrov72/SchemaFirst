import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from assets import MODELS, write, sha
from cases import digest
from plan import slots
import run
from verify import (
    inputs,
    verify_schedule,
    new_attempt,
    save_block,
    load_block,
    trace,
    commit,
    committed,
    check_block,
)


class Trial(unittest.TestCase):
    def setUp(self):
        self.meta = dict(eos=[5], vocab=100, block=4)
        self.feature = dict(
            limit=9, schema=[1, 2, 3], control=[1, 5, 3], prompt_len=6, prompt_sha="x"
        )
        self.row = dict(
            id="u",
            rep=0,
            slot=0,
            number=0,
            model="m",
            suite="s",
            method="schema",
            prompt_len=6,
            prompt_sha="x",
            hint=[1, 2, 3],
            prefix_len=3,
            block=4,
            prepare_ns=1,
            ready_ns=2,
            ns=100,
            base=30,
            peak=40,
            ids=[1, 2, 4, 5],
            ids_sha=digest([1, 2, 4, 5]),
            done=True,
            text="x",
            log=[
                ["prefill", [], [1], 0, 1, 0, 12],
                ["schema", [2, 3], [2, 4, 6], 1, 2, 4, 21],
                ["dflash", [5, 3, 9], [5, 2, 4, 9], 1, 1, 4, 37],
            ],
        )

    def test_schedule(self):
        phases = [0, 0]
        for model in MODELS:
            public, _, blocks, _ = inputs(model)
            self.assertEqual(len(blocks), 83)
            for b in blocks:
                s = list(slots(b))
                self.assertEqual(len(s), len(b["first"]) * 2)
                self.assertEqual([x[:2] for x in s], [x[:2] for x in s[::-1]])
                phases[b["phase"]] += len(s)
            blocks[0]["first"][0][1] = "extra"
            with self.assertRaises(ValueError):
                verify_schedule(model, public, blocks)
        self.assertEqual(phases, [19248, 44368])

    def test_prefix_and_rollback(self):
        trace(self.row, self.feature, self.meta)
        r = self.row
        r.update(method="wrong", hint=[1, 5, 3])
        r["log"][1] = ["wrong", [5, 3], [2, 4, 6], 0, 1, 4, 21]
        r["log"][2] = ["dflash", [4, 5, 3], [4, 5, 7, 4], 2, 2, 4, 37]
        trace(r, self.feature, self.meta)
        r["log"][1][3] = 1
        with self.assertRaises(ValueError):
            trace(r, self.feature, self.meta)

    def test_tampering(self):
        for k, v in [
            ("done", False),
            ("ids", [1, 2, 4, 4]),
            ("ids_sha", "x"),
            ("ready_ns", 15),
            ("prefix_len", 1),
            ("peak", 1),
            ("hint", [1, 2, 4]),
            ("prompt_len", 8),
        ]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                trace(dict(self.row, **{k: v}), self.feature, self.meta)
        for i, v in [
            (0, "header"),
            (1, [2, 7]),
            (2, [2, 3, 4]),
            (3, 2),
            (4, 3),
            (5, 3),
            (6, 3),
        ]:
            r = copy.deepcopy(self.row)
            r["log"][1][i] = v
            with self.subTest(i=i), self.assertRaises(ValueError):
                trace(r, self.feature, self.meta)

    def test_block_and_recovery(self):
        b = dict(model="m", suite="s", number=0, first=[["u", "schema"]])
        rows = [self.row, dict(self.row, rep=1)]
        check_block(rows, b, {"u": self.feature}, self.meta)
        for incorrect in [rows[:1], rows[::-1], rows + rows]:
            with self.assertRaises(ValueError):
                check_block(incorrect, b, {"u": self.feature}, self.meta)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            old = new_attempt(d)
            write(old / "begin.json", b)
            self.assertIsNone(committed(d, b, "pin"))
            current = new_attempt(d)
            self.assertNotEqual(current, old)
            for f in ["begin", "end"]:
                write(current / (f + ".json"), b)
            path = current / "events.jsonl.gz"
            save_block(path, rows)
            self.assertEqual(load_block(path), rows)
            self.assertIsNone(committed(d, b, "pin"))
            commit(current, b, "pin")
            self.assertEqual(committed(d, b, "pin"), current)
            with self.assertRaises(ValueError):
                committed(d, b, "other")
            with self.assertRaises(ValueError):
                committed(d, dict(b, number=3), "pin")
            (current / "begin.json").write_text("bad")
            with self.assertRaises(ValueError):
                committed(d, b, "pin")

    def test_prediction_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pin = root / "pin"
            pin.write_bytes(b"a")
            f = root / "output/prediction/SHA256SUMS"
            f.parent.mkdir(parents=True)
            data = f.parent / "model.json"
            data.write_text("{}", encoding="utf-8")
            f.write_text(f"{sha(data)}  model.json\n")
            write(root / "prep/forecast.json", dict(pin=sha(pin), sha256=sha(f)))
            with patch.object(run, "ROOT", root), patch.object(run, "PIN", pin):
                self.assertEqual(run.check_seal(), sha(f))
                data.write_bytes(b"new")
                with self.assertRaises(ValueError):
                    run.check_seal()


if __name__ == "__main__":
    unittest.main()
