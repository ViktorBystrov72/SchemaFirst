"""Portable data identities and supplementary receipt checks. No model calls."""

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import assets
import cases
import choice_cost
import completed
import ledger
import metadata
import predict
import quality
import replay
import secondary


class Release(unittest.TestCase):
    def test_paired_inputs(self):
        self.assertEqual(cases.DATA, assets.ROOT / "data")
        self.assertEqual(predict.REQUESTS, cases.DATA / "requests.jsonl")
        self.assertEqual(predict.REQUESTS_SHA, cases.REQUEST_SHA256)
        self.assertEqual(list(cases.load_cases()), list(quality.load_answers()))
        self.assertEqual(len(predict.layout()), 994)
        metadata.verify_plan(cases.DATA)

    def test_cache_network_is_opt_in(self):
        with TemporaryDirectory() as folder, patch.object(metadata, "fetch") as request:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "missing metadata"):
                metadata.prepare(root)
            request.assert_not_called()
            metadata.prepare(root, True)
            request.assert_called_once()
            items = request.call_args.args[0]
            self.assertTrue(items)
            self.assertTrue(
                all(p.suffix in {".json", ".jinja", ".txt"} for p, _, _ in items)
            )
            self.assertTrue(
                all(u.startswith("https://huggingface.co/") for _, u, _ in items)
            )
            target = assets.paths(assets.MODELS[0], root)[0]
            target.mkdir(parents=True)
            (target / "unexpected.py").touch()
            with self.assertRaisesRegex(ValueError, "unexpected checkpoint"):
                metadata.prepare(root, True)
            request.assert_called_once()

    def test_secondary_receipt(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            pin = root / "prep/frozen.json"
            assets.write(
                pin, dict(utc=datetime(2000, 1, 1, tzinfo=timezone.utc).isoformat())
            )
            for name in secondary.FILES:
                path = root / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(b"original")
            with (
                patch.object(secondary, "ROOT", root),
                patch.object(secondary, "PIN", pin),
                patch.object(choice_cost, "ROOT", root),
                patch.object(choice_cost, "PLAN", root / "prep/calibration.json"),
                patch.object(choice_cost, "verify", return_value="p"),
            ):
                stamp = secondary.validate("p", initialize=True)
                self.assertEqual(stamp, secondary.validate("p", initialize=True))
                self.assertEqual(
                    choice_cost.plans(), choice_cost.allocate(predict.layout())
                )
                schedule = assets.read(choice_cost.PLAN)
                original = choice_cost.PLAN.read_bytes()
                schedule["lists"]["bfcl"][1][0].reverse()
                choice_cost.PLAN.unlink()
                assets.write(choice_cost.PLAN, schedule)
                with self.assertRaisesRegex(ValueError, "list drift"):
                    choice_cost.plans(freeze=True)
                choice_cost.PLAN.write_bytes(original)
                self.assertEqual(stamp, secondary.validate("p"))
                with self.assertRaises(ValueError):
                    secondary.validate("wrong")
                # Replay paths call validate without issuing a new forecast.
                source = root / "derived/train.jsonl"
                assets.write(source, [{"v": 1}, {"v": 2}], lines=True)
                assets.write(root / "derived/train-blocks.jsonl", [{}], lines=True)
                forecast = root / "prep/forecast.json"
                folder = root / "output/prediction"
                assets.write(folder / "predictions.jsonl", [{}], lines=True)
                assets.write(folder / "model.json", {})
                (folder / "SHA256SUMS").write_bytes(b"mock")
                record = dict(
                    utc="2099-01-01T00:00:00+00:00",
                    source=assets.sha(source),
                    assignments=2,
                    pairs=1,
                )
                assets.write(forecast, record)
                self.assertEqual(stamp, secondary.validate("p"))
                for key, bad in (
                    ("source", "changed"),
                    ("assignments", 1),
                    ("pairs", True),
                ):
                    with self.subTest(key=key):
                        forecast.write_text(assets.compact({**record, key: bad}))
                        with self.assertRaisesRegex(ValueError, "forecast source"):
                            secondary.validate("p")
                forecast.write_text(assets.compact(record))
                trial = root / "raw/model/block-000/try-001"
                assets.write(
                    trial / "begin.json", {"before": {"utc": assets.read(pin)["utc"]}}
                )
                self.assertEqual(stamp, secondary.validate("p"))
                assets.write(trial / "accepted.json", {})
                with self.assertRaisesRegex(ValueError, "late declaration"):
                    choice_cost.plans(freeze=True)
                with self.assertRaisesRegex(ValueError, "follows a trial"):
                    secondary.validate("p")
                (root / "code/milestones.py").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "supplementary files changed"):
                    secondary.validate("p", initialize=True)

    def test_release_coverage(self):
        for module in (
            "eligibility",
            "milestones",
            "order",
            "refusal_source",
            "refusals",
            "transitions",
            "beyond",
            "calibrate",
            "choice_cost",
            "completed",
            "history",
            "history_cost",
            "history_inputs",
            "history_policy",
        ):
            self.assertIn(f"code/{module}.py", secondary.FILES)
        for protocol in (
            "progress",
            "calibration",
            "eligibility",
            "history",
            "order",
            "refusals",
        ):
            self.assertIn(f"protocol/{protocol}.md", secondary.FILES)
        for suite in (
            "eligibility",
            "history",
            "history_policy",
            "order",
            "refusal_source",
            "refusals",
        ):
            self.assertIn(f"tests/test_{suite}.py", secondary.FILES)
        self.assertEqual(len(completed.replay_files(replay.ANALYSES)), 21)
        self.assertTrue({"milestones", "transitions", "beyond"} <= set(replay.ANALYSES))
        inventory = ledger.collect()
        for name in secondary.FILES:
            self.assertEqual(inventory[name], assets.sha(assets.ROOT / name))

    def test_no_retroactive_secondary_receipt(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(secondary, "ROOT", Path(folder)),
            patch.object(secondary, "FILES", ()),
        ):
            (Path(folder) / "raw/model/block-000/try-001").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "before the first trial"):
                secondary.validate("pin", initialize=True)
