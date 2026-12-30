"""Exercise real publication and restart paths with tiny, offline fixtures."""

from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import assets
import ledger
import metadata
import predict
import run
import seal


class Workspace(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.pin = self.root / "prep/frozen.json"
        self.enterContext(redirect_stdout(StringIO()))


class FilePublication(Workspace):
    def test_restart_after_process_exit_during_write(self):
        # An abrupt exit leaves the private directory behind, unlike an exception.
        path = self.root / "prep/calibration.json"
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-S",
                "-c",
                """
import os
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import assets

def stop(path, data, **kwargs):
    path.write_bytes(data[:1].encode("utf-8"))
    os._exit(72)

Path.write_text = stop
assets.write(Path(sys.argv[2]), {"version": 1})
""",
                str(Path(assets.__file__).resolve().parent),
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 72, result.stderr)
        self.assertFalse(path.exists())
        [partial] = path.parent.rglob(path.name)
        self.assertEqual(partial.read_bytes(), b"{")
        assets.write(path, {"version": 1})
        self.assertEqual(assets.read(path), {"version": 1})
        self.assertEqual(partial.read_bytes(), b"{")

    def test_no_replacement_even_if_another_file_appears_before_link(self):
        target = self.root / "derived/train.jsonl"
        original = os.link

        def collide(source, destination):
            self.assertEqual(Path(destination), target)
            self.assertEqual(Path(source).read_bytes(), b'{"trial":2}\n')
            target.write_bytes(b"first")
            original(source, destination)

        with patch.object(os, "link", collide), self.assertRaises(FileExistsError):
            assets.write(target, [{"trial": 2}], lines=True)
        self.assertEqual(target.read_bytes(), b"first")


class ForecastPublication(Workspace):
    def setUp(self):
        super().setUp()
        self.fit = self.root / "output/prediction"
        self.receipt = self.root / "prep/forecast.json"
        self.train = self.root / "derived/train.jsonl"
        self.blocks = self.root / "derived/train-blocks.jsonl"
        self.bundle = {"model.json": b"{}\n", "predictions.jsonl": b'{"y":1}\n'}
        assets.write(self.pin, {"test": True})
        assets.write(self.root / "data/features.jsonl", [{}], lines=True)
        assets.write(
            self.root / "data/plan.jsonl",
            [dict(model="m", number=i, phase=i) for i in (0, 1)],
            lines=True,
        )
        self.enterContext(patch.object(run, "ROOT", self.root))
        self.enterContext(patch.object(run, "PIN", self.pin))
        self.enterContext(patch.object(seal, "ROOT", self.root))
        # Only input acquisition and fitting are stubbed. Real code writes and
        # verifies the tables, predictions, checksum manifest and final receipt.
        for name, value in (
            ("verify", assets.sha(self.pin)),
            ("validate", None),
            ("features", {"example": {}}),
            ("layout", {}),
            ("audit", ([{"ns": 1}], [{"events": 1}], {})),
            ("times", {}),
            ("manifest", self.bundle),
        ):
            self.enterContext(patch.object(seal, name, return_value=value))

    def snapshot(self):
        files = [self.train, self.blocks, *self.fit.iterdir(), self.receipt]
        return {
            p: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in files
        }

    def check_restart(self):
        self.assertFalse(self.fit.exists())
        self.assertFalse(self.receipt.exists())
        seal.create()
        self.assertEqual(run.check_seal(), predict.verify_fit(self.fit, self.bundle))
        self.assertEqual(assets.read(self.receipt)["source"], assets.sha(self.train))
        before = self.snapshot()
        seal.create()
        self.assertEqual(self.snapshot(), before)

    def test_interruption_during_training_table_write(self):
        original = Path.write_text

        def stop(path, data, **kwargs):
            if path.name == self.train.name:
                original(path, data[:1], **kwargs)
                raise InterruptedError
            return original(path, data, **kwargs)

        with (
            patch.object(Path, "write_text", stop),
            self.assertRaises(InterruptedError),
        ):
            seal.create()
        self.assertFalse(self.train.exists())
        self.check_restart()

    def test_interruption_during_prediction_write(self):
        original = Path.write_bytes

        def stop(path, data):
            if path.name == "predictions.jsonl":
                original(path, data[:1])
                raise InterruptedError
            return original(path, data)

        with (
            patch.object(Path, "write_bytes", stop),
            self.assertRaises(InterruptedError),
        ):
            seal.create()
        self.assertTrue(self.train.is_file() and self.blocks.is_file())
        self.check_restart()

    def test_verification_precedes_publication(self):
        original = Path.rename

        def stop(staged, destination):
            if Path(destination) == self.fit:
                verify.assert_called_with(staged, self.bundle)
                self.assertEqual(
                    set(p.name for p in staged.iterdir()), {*self.bundle, "SHA256SUMS"}
                )
                raise InterruptedError
            return original(staged, destination)

        with (
            patch.object(seal, "verify_fit", wraps=predict.verify_fit) as verify,
            patch.object(Path, "rename", stop),
            self.assertRaises(InterruptedError),
        ):
            seal.create()
        self.check_restart()

    def test_bad_staged_prediction_is_not_published(self):
        def corrupt(folder, bundle):
            result = predict.write_fit(folder, bundle)
            (folder / "model.json").write_bytes(b"{")
            return result

        with patch.object(seal, "write_fit", corrupt), self.assertRaises(ValueError):
            seal.create()
        self.check_restart()

    def test_interruption_after_fit_before_receipt(self):
        (self.root / "raw/m/block-000/try-001").mkdir(parents=True)
        original = os.link

        def stop(source, destination):
            if Path(destination) == self.receipt:
                predict.verify_fit(self.fit, self.bundle)
                raise InterruptedError
            return original(source, destination)

        with patch.object(os, "link", stop), self.assertRaises(InterruptedError):
            seal.create()
        self.assertFalse(self.receipt.exists())
        before = {p: (p.stat().st_ino, p.read_bytes()) for p in self.fit.iterdir()}
        seal.create()
        self.assertEqual(run.check_seal(), predict.verify_fit(self.fit, self.bundle))
        self.assertEqual(
            before, {p: (p.stat().st_ino, p.read_bytes()) for p in self.fit.iterdir()}
        )

    def test_no_first_seal_when_a_holdout_attempt_already_exists(self):
        # Even an empty attempt directory marks the start of phase one.
        (self.root / "raw/m/block-001/try-002").mkdir(parents=True)
        with self.assertRaisesRegex(
            ValueError, "forecast receipt missing after transfer began"
        ):
            seal.create()
        for output in (self.train, self.blocks, self.fit, self.receipt):
            self.assertFalse(output.exists())

    def test_existing_receipt_remains_valid_after_holdout_start(self):
        seal.create()
        before = self.snapshot()
        (self.root / "raw/m/block-001/try-001").mkdir(parents=True)
        seal.create()
        self.assertEqual(self.snapshot(), before)

    def test_no_replacement_for_receipt_lost_after_holdout_start(self):
        seal.create()
        self.receipt.rename(self.root / "lost.json")
        holdout = self.root / "raw/m/block-001/try-001"
        holdout.mkdir(parents=True)
        for marker in (False, True):
            with self.subTest(accepted=marker):
                if marker:
                    assets.write(holdout / "accepted.json", {})
                before = {
                    p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()
                }
                with self.assertRaisesRegex(
                    ValueError, "forecast receipt missing after transfer began"
                ):
                    seal.create()
                self.assertFalse(self.receipt.exists())
                self.assertEqual(
                    before,
                    {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()},
                )

    def test_receipt_must_describe_the_recomputed_source(self):
        seal.create()
        original = assets.read(self.receipt)
        for key, other in (
            ("source", "0" * 64),
            ("assignments", original["assignments"] + 1),
            ("pairs", original["pairs"] + 1),
            ("assignments", True),
            ("pairs", 1.0),
        ):
            with self.subTest(field=key, value=other):
                self.receipt.write_text(
                    assets.compact(original | {key: other}), encoding="utf-8"
                )
                before = self.snapshot()
                with self.assertRaisesRegex(
                    ValueError, "forecast source receipt mismatch"
                ):
                    seal.create()
                self.assertEqual(self.snapshot(), before)

    def test_no_reconstruction_after_receipt(self):
        seal.create()
        before = self.snapshot()
        for path in (self.train, self.blocks, *self.fit.iterdir(), self.fit):
            with self.subTest(path=path.name):
                moved = path.rename(self.root / "held")
                try:
                    with self.assertRaisesRegex(
                        ValueError, "sealed forecast inputs missing"
                    ):
                        seal.create()
                    self.assertFalse(path.exists())
                finally:
                    moved.rename(path)
        self.assertEqual(self.snapshot(), before)

    def test_no_repair_of_changed_results(self):
        seal.create()
        for path in (self.train, self.blocks, *self.fit.iterdir()):
            with self.subTest(path=path.name):
                old = path.read_bytes()
                path.write_bytes(b"changed")
                before = self.snapshot()
                with self.assertRaises(ValueError):
                    seal.create()
                self.assertEqual(self.snapshot(), before)
                path.write_bytes(old)


class PilotEnvironments(Workspace):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(ledger, "ROOT", self.root))
        self.enterContext(patch.object(metadata, "verify_plan"))
        self.enterContext(patch.object(ledger, "inputs"))
        self.enterContext(patch.object(ledger, "collect", return_value={}))
        self.enterContext(patch.object(ledger, "sources", return_value={}))
        self.pilots = self.root / "prep/pilot"
        for model in assets.MODELS:
            assets.write(self.root / "prep/assets" / (model + ".json"), {})
            self.record(model, "try-001", "3.12.13")

    def record(self, model, attempt, python):
        probe = {"full": [1], "runs": [{"ids": [1]}]}
        for role in ("target", "pair"):
            folder = self.pilots / model / role / attempt
            begin = folder / "begin.json"
            assets.write(
                begin,
                dict(model=model, kind=role, runner={}, environment={"python": python}),
            )
            assets.write(
                folder / "passed.json",
                dict(
                    model=model,
                    kind=role,
                    start=assets.sha(begin),
                    probes=[probe, probe],
                ),
            )

    def test_mixed_pilots_cannot_be_frozen(self):
        self.record(assets.MODELS[-1], "try-002", "3.12.16")
        with self.assertRaisesRegex(ValueError, "pilot environments"):
            ledger.freeze(self.pin)
        self.assertFalse(self.pin.exists())

    def test_verification_rejects_consistently_recorded_but_mixed_pilots(self):
        ledger.freeze(self.pin)
        self.assertEqual(ledger.verify(self.pin), assets.sha(self.pin))
        model = assets.MODELS[-1]
        self.record(model, "try-002", "3.12.16")
        previous = assets.read(self.pin)
        previous["models"][model]["pilots"] = ledger.pilots(model, self.pilots, {})
        mixed = self.pin.with_name("mixed.json")
        assets.write(mixed, previous)
        with self.assertRaisesRegex(ValueError, "pilot environments"):
            ledger.verify(mixed)
