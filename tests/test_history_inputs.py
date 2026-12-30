"""Offline compatibility checks for the optional history reports."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import assets
import history
import history_cost
import history_inputs


class HistoryInputs(unittest.TestCase):
    def test_exact_four_conditions(self):
        checks = {}
        for arm in history.CHECKS_AC:
            data = {
                m: dict(ms=dict(estimate=1.0, lower95=0.25)) for m in history.METHODS
            }
            checks[arm] = dict(effects=dict(measured=data))
        checks["C"]["effects"]["measured"]["schema"]["ms"]["lower95"] = 0.0
        result = dict(
            preview=True,
            history_supported=history.check_decision(checks),
            checks=checks,
        )
        with TemporaryDirectory() as folder:
            args = Path(folder), history.CHECKS_AC, history.METHODS
            history_inputs.export_checks(result, *args)
            with (args[0] / "history-checks.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)
            self.assertEqual(sum(row["passes"] == "True" for row in rows), 3)
            self.assertEqual(rows[-1]["lower95_ms"], "0.0")
            self.assertTrue(all(row["history_supported"] == "False" for row in rows))
            with self.assertRaisesRegex(ValueError, "inconsistent history decision"):
                history_inputs.export_checks(
                    result | dict(history_supported=True), *args
                )

    def test_setup_receipt(self):
        loops = {k: [9600] * 50 for k in history_cost.SELECTORS}
        before = dict(hardware="Pilot CPU", last="2020-01-01T00:00:00+00:00")
        source = Path(__file__)
        expected = {"history": [True, False]}
        record = dict(
            hardware="Pilot CPU",
            first="2020-01-02T00:00:00+00:00",
            last="2020-01-02T00:00:01+00:00",
            decoder="none",
            loop_ns=loops,
            setup_ns=history_cost.describe(loops),
            n=96,
            loops=50,
            selector=assets.sha(assets.ROOT / "code/history_policy.py"),
            measurement=assets.sha(assets.ROOT / "code/history_cost.py"),
            protocol=assets.sha(assets.ROOT / "protocol/history.md"),
            source=assets.sha(source),
            choices="token",
            blocks="blocks",
            decisions=history.digest(expected),
        )
        args = source, "token", "blocks", expected, before
        self.assertEqual(
            history.verify_setup(record, *args),
            dict.fromkeys(history_cost.SELECTORS, 100),
        )
        for name, change in (
            ("hardware", "Other"),
            ("n", 95),
            ("loops", 49),
            ("decoder", "other"),
            ("first", before["last"]),
            ("last", record["first"]),
            *(
                (k, "bad")
                for k in (
                    "source",
                    "blocks",
                    "choices",
                    "decisions",
                    "selector",
                    "measurement",
                    "protocol",
                )
            ),
            ("setup_ns", {}),
        ):
            with self.subTest(field=name), self.assertRaises(ValueError):
                history.verify_setup(record | {name: change}, *args)

    def test_baseline_matches_calibration(self):
        links = {k: k for k in ("plan", "source", "forecast", "cost")}
        earlier = dict(positive=dict(ridge=1, calibrated=2))
        lookup = dict(ridge=8, calibrated=3)
        mock = dict(
            **links,
            **earlier,
            preview=True,
            cost_ns=lookup,
            seeds=history_inputs.SEEDS,
            draws=history_inputs.DRAWS,
            models={m: dict.fromkeys(assets.SUITES) for m in assets.MODELS},
        )
        with (
            patch.object(history_inputs, "bindings", return_value=links),
            patch.object(
                history_inputs, "load_checked", return_value=(earlier, lookup)
            ),
            patch.object(history_inputs, "read", return_value=mock) as saved,
        ):
            args = None, None, None, None, True
            self.assertEqual(
                history_inputs.baseline(*args), (earlier, lookup, mock, links)
            )
            for field in mock:
                saved.return_value = mock | {field: {} if field == "models" else None}
                with (
                    self.subTest(field=field),
                    self.assertRaisesRegex(ValueError, "unverified"),
                ):
                    history_inputs.baseline(*args)

    def test_setup_requires_completed_acquisition_before_any_timing(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(
                history_cost, "measurement_host", side_effect=ValueError("host")
            ),
            patch.object(history_cost, "measure_cases") as timer,
        ):
            target = Path(folder) / "cost.json"
            with self.assertRaisesRegex(ValueError, "host"):
                history_cost.measure(None, target, None, None)
            timer.assert_not_called()
            self.assertFalse(target.exists())
