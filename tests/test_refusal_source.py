"""Exercise the package's completed-replay checks on a tiny marked fixture."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from assets import MODELS, sha, write
import completed
import refusal_source as rf
import replay


class RefusalSourceTest(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.raw = root / "raw"
        self.raw.mkdir()
        dest = root / "replay-1"
        self.source = dest / "derived"
        self.receipt = dest / "replayed.json"
        pin = root / "prep/frozen.json"
        host = {"synthetic": True}
        pilots = {k: {"environment": host} for k in ("target", "pair")}
        write(pin, dict(models={m: dict(pilots=pilots) for m in MODELS}))
        write(root / "protocol/refusals.md", "example protocol")
        write(self.source / "rows.jsonl", [dict(synthetic=True)], lines=True)
        source = sha(self.source / "rows.jsonl")
        write(dest / "prediction/SHA256SUMS", "example")
        guard = sha(dest / "prediction/SHA256SUMS")
        self.traces = dict(
            meta=dict(
                pin=sha(pin),
                guard=guard,
                secondary="receipt",
                source=source,
                blocks=664,
                last="2000-05-01T00:00:00+00:00",
            ),
            counts=dict(pairs=15904, repeat_comparisons=31808),
        )
        self.hardware = dict(pin=sha(pin), environment=host)
        write(self.source / "traces.json", self.traces)
        write(self.source / "hardware.json", self.hardware)
        write(
            self.source / "milestones.json",
            dict(
                synthetic=True,
                source=source,
                pin=sha(pin),
                forecast=guard,
                blocks=664,
                rows=63616,
                pairs=15904,
            ),
        )
        write(self.source / "effects.json", dict(source=source))
        for name in ("model.json", "predictions.jsonl"):
            write(root / "output/prediction" / name, {})
        # The original research checkout also runs these tests before packaging.
        analyses = set(replay.ANALYSES) | {"milestones"}
        self.enterContext(patch.object(replay, "ANALYSES", analyses))
        files = {}
        for name in sorted(completed.replay_files(analyses)):
            if not (dest / name).exists():
                write(dest / name, {})
            files[name] = sha(dest / name)
        write(
            self.receipt,
            dict(pin=sha(pin), forecast=guard, secondary="receipt", files=files),
        )
        self.hashes = {k: files[name] for k, name in rf.TABLES.items()}
        self.hashes["protocol"] = sha(root / "protocol/refusals.md")

        # Exercise completed.evidence itself. Only acquisition and full block I/O
        # are replaced, so the test never touches a real ledger or real raw data.
        self.enterContext(patch.object(rf, "ROOT", root))
        self.enterContext(patch.object(completed, "ROOT", root))
        self.enterContext(patch.object(completed, "PIN", pin))
        self.enterContext(patch.object(completed, "verify", return_value=sha(pin)))
        self.enterContext(patch.object(completed, "check_seal", return_value=guard))
        self.enterContext(patch.object(completed, "validate", return_value="receipt"))
        self.accepted = self.enterContext(patch.object(completed, "accepted_blocks"))

    def verify(self):
        return rf.provenance(
            self.source, self.raw, self.traces, self.hardware, self.hashes
        )

    def test_completed_marked_replay(self):
        self.assertIs(self.verify(), True)
        self.accepted.assert_called_once_with(
            self.hardware["pin"], self.source / "full-blocks.jsonl"
        )
        self.accepted.side_effect = ValueError("changed commitment")
        with self.assertRaisesRegex(ValueError, "commitment"):
            self.verify()

    def test_requires_own_raw(self):
        self.raw = self.raw.parent / "foreign"
        self.raw.mkdir()
        with self.assertRaisesRegex(ValueError, "accepted blocks"):
            self.verify()
        self.accepted.assert_not_called()

    def test_no_implicit_synthetic_mode(self):
        for host in (
            {},
            {"hardware": "SYNTHETIC ONLY"},
            {"synthetic": 1},
            {"synthetic": "yes"},
            {"hardware": "Test CPU"},
        ):
            self.hardware["environment"] = host
            with (
                self.subTest(host=host),
                self.assertRaisesRegex(ValueError, "synthetic"),
            ):
                self.verify()
        self.hardware.update(environment={"synthetic": True}, synthetic=False)
        with self.assertRaisesRegex(ValueError, "synthetic"):
            self.verify()

    def test_changed_file(self):
        (self.source / "full-blocks.jsonl").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed replay file"):
            self.verify()

    def test_incomplete_replay(self):
        from assets import read

        receipt = read(self.receipt)
        receipt["files"].pop("prediction/model.json")
        self.receipt.unlink()
        write(self.receipt, receipt)
        with self.assertRaisesRegex(ValueError, "incomplete replay"):
            self.verify()

    def test_all_hashes_and_counters(self):
        for obj, keys in (
            (self.hashes, tuple(self.hashes)),
            (self.hardware, ("pin",)),
            (self.traces["meta"], ("pin", "guard", "secondary", "source", "blocks")),
            (self.traces["counts"], ("pairs", "repeat_comparisons")),
        ):
            for key in keys:
                with (
                    self.subTest(key=key),
                    patch.dict(obj, {key: None}),
                    self.assertRaises(ValueError),
                ):
                    self.verify()
