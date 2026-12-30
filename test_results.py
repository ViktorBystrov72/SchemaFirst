"""Verify the static results page against the paired summaries without model data."""

import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "docs"


def records(name):
    with (SITE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (SITE / "index.html").read_text(encoding="utf-8")
        match = re.search(
            r'<script id="source" type="application/json">(.*?)</script>',
            cls.html,
            re.DOTALL,
        )
        cls.data = json.loads(match.group(1))

    def test_example_tool(self):
        output = subprocess.check_output(
            [
                sys.executable,
                "-I",
                "-B",
                "-S",
                "example.py",
                "--mcp-tool",
                "examples/weather.json",
                "--request",
                "Weather in Lima?",
            ],
            cwd=ROOT,
        )
        self.assertEqual(
            json.loads(output)["proposal_before_tokenization"],
            '{"name": "weather", "arguments": {"city": "',
        )

    def test_page_links(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("https://viktorbystrov72.github.io/SchemaFirst/", readme)
        links = re.findall(r'href="([^"]+)"', self.html)
        local = {link for link in links if not link.startswith("https://")}
        self.assertEqual(
            local,
            {
                "methods.csv",
                "pairs.csv",
                "prediction.csv",
                "pdf/schemafirst-transfer-en.pdf",
                "pdf/schemafirst-transfer-ru.pdf",
            },
        )
        for link in local:
            self.assertTrue((SITE / link).is_file(), link)
        self.assertFalse(self.data["preview"])

    def test_times_and_predictions(self):
        cases = self.data["cells"]
        methods = records("methods.csv")
        predictions = records("prediction.csv")
        self.assertEqual(len(methods), 256)
        self.assertEqual(len(predictions), 64)
        self.assertEqual(sum(int(r["n"]) for r in methods), 63616)
        for r in methods:
            t = cases[r["model"]][r["suite"]]["timings"][r["method"]]
            self.assertEqual(int(r["n"]), t["n"])
            self.assertEqual(float(r["mean_ms"]), t["ms"])
            self.assertEqual(int(r["strict"]), t["strict"])
        for r in predictions:
            f = cases[r["model"]][r["suite"]]["forecast"]
            self.assertEqual(float(r["mae_ridge"]), f["mae_log100"]["ridge"])

    def test_pairing_and_effects(self):
        pairs = records("pairs.csv")
        self.assertEqual(len(pairs), 320)
        matched = 0
        faster = 0
        seen = set()
        for r in pairs:
            a, b = r["base"], r["variant"]
            key = (r["model"], r["suite"], a, b)
            self.assertNotIn(key, seen)
            seen.add(key)
            cell = self.data["cells"][r["model"]][r["suite"]]
            pair = cell["pairs"][f"{a}__{b}"]
            for metric in (
                "saved_ms",
                "throughput_pct",
                "latency_pct",
                "passes_saved",
                "strict_change_pp",
                "extra_first_tokens",
            ):
                for source, suffix in (
                    ("estimate", ""),
                    ("low", "_lo"),
                    ("high", "_hi"),
                ):
                    self.assertEqual(
                        float(r[metric + suffix]), pair[metric][source], key
                    )
            times = cell["timings"]
            gain = 100 * (times[a]["ms"] / times[b]["ms"] - 1)
            self.assertAlmostEqual(float(r["throughput_pct"]), gain)
            if (a, b) == ("dflash", "schema"):
                self.assertEqual(int(r["same_ids"]), int(r["pairs"]))
                matched += int(r["same_ids"])
                faster += float(r["saved_ms"]) > 0
        self.assertEqual((matched, faster), (15904, 47))


if __name__ == "__main__":
    unittest.main()
