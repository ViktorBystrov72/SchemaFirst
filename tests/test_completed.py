"""Offline checks for CPU cost receipts. These tests never measure the host."""

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import assets
import choice_cost
import completed


class Completed(unittest.TestCase):
    def test_cpu_matches_acquisition(self):
        host = dict(hardware="Test CPU", memory=512, os="1.2.3")
        with (
            patch.object(
                completed,
                "evidence",
                return_value=(host, datetime(2000, 1, 1, tzinfo=timezone.utc)),
            ),
            patch.object(completed.platform, "system", return_value="Darwin"),
            patch.object(completed.platform, "machine", return_value="arm64"),
            patch.object(completed.platform, "mac_ver", return_value=("1.2.3",)),
            patch.object(completed.subprocess, "check_output") as cpu,
        ):
            cpu.side_effect = ["Test CPU", b"512"]
            self.assertEqual(completed.measurement_host(None), "Test CPU")
            for hardware, memory in (("Other", b"512"), ("Test CPU", b"1024")):
                cpu.side_effect = [hardware, memory]
                with self.assertRaisesRegex(ValueError, "different acquisition host"):
                    completed.measurement_host(None)

    def test_cannot_time_an_incomplete_replay(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(completed, "verify", return_value="ledger"),
            patch.object(completed, "check_seal", return_value="guard"),
            patch.object(completed, "validate", return_value="supplement"),
            patch.object(choice_cost, "timed") as timer,
            patch.object(completed.subprocess, "check_output") as cpu,
        ):
            root = Path(folder)
            assets.write(
                root / "replayed.json",
                dict(pin="ledger", forecast="guard", secondary="supplement", files={}),
            )
            with self.assertRaisesRegex(ValueError, "incomplete replay"):
                choice_cost.experiment(root / "derived/rows.jsonl")
            timer.assert_not_called()
            cpu.assert_not_called()

    def test_cost_is_bound_to_host_forecast_and_plan(self):
        clock = datetime(2020, 1, 1, tzinfo=timezone.utc)
        with (
            TemporaryDirectory() as folder,
            patch.object(completed, "ROOT", Path(folder)),
            patch.object(completed, "check_seal", return_value="guard"),
            patch.object(
                completed,
                "evidence",
                return_value=({"hardware": "Recorded CPU"}, clock),
            ),
        ):
            root = Path(folder)
            forecast = root / "output/prediction/predictions.jsonl"
            code = root / "code/choice_cost.py"
            plan = root / "prep/calibration.json"
            for path in (forecast, code, plan):
                assets.write(path, path.name)
            record = dict(
                hardware="Recorded CPU",
                decoder="none",
                code=assets.sha(code),
                plan=assets.sha(plan),
                pin="guard",
                first="2020-01-02T00:00:00+00:00",
                last="2020-01-03T00:00:00+00:00",
            )
            completed.validate_cost(None, forecast, record, False)
            for field, value in (
                ("hardware", "Other"),
                ("decoder", "mlx"),
                ("first", clock.isoformat()),
                ("last", clock.isoformat()),
                ("plan", "other"),
                ("code", "other"),
                ("pin", "other"),
            ):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    completed.validate_cost(
                        None, forecast, record | {field: value}, False
                    )
            with self.assertRaisesRegex(ValueError, "different forecast"):
                completed.validate_cost(None, code, record, False)
            with self.assertRaisesRegex(ValueError, "wrong cost host"):
                completed.validate_cost(None, forecast, record, True)
