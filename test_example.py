"""Run with python3.12 -I -B test_example.py. No weights, network or MLX."""

from contextlib import nullcontext, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import example  # noqa: E402
import device  # noqa: E402
import engine  # noqa: E402


def cli(*args, text="", ok=True):
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-S", example.__file__, *args],
        input=text,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode != (0 if ok else 2):
        raise AssertionError(result.stderr)
    return result.stdout if ok else result.stderr


class Preview(unittest.TestCase):
    def test_help_and_defaults_without_site_packages(self):
        self.assertIn("--preview", cli("-h"))
        self.assertIn("unrecognized arguments", cli("--ru", "--preview", ok=False))
        self.assertEqual(cli(), cli("--preview"))
        report = json.loads(cli())
        self.assertEqual(report["mode"], "preview")
        self.assertNotIn("input_ids", report)
        self.assertEqual(
            report["proposal_before_tokenization"],
            '{"name": "route", "arguments": {"origin": "',
        )

    def test_csv_and_stdin(self):
        report = json.loads(
            cli("--csv", "--model", "llama_8", "--request", "-", text="A → B")
        )
        self.assertEqual(
            report["proposal_before_tokenization"], "source,target,weight\n"
        )
        self.assertEqual(report["block_width_including_anchor"], 10)
        self.assertEqual(report["output_budget"], 256)
        self.assertTrue(report["messages"][0]["content"].endswith("A → B"))
        self.assertIn("not allowed", cli("--csv", "--schema", "schema.json", ok=False))
        self.assertIn("not allowed", cli("--preview", "--run", ok=False))

    def test_custom_tool_and_invalid_inputs(self):
        with TemporaryDirectory() as root:
            schema = Path(root) / "tool.json"
            tool = {
                "name": "lookup",
                "parameters": {
                    "properties": {"n": {"type": "integer"}, "tags": {"type": "array"}},
                    "required": ["tags"],
                },
            }
            schema.write_text(json.dumps(tool))
            self.assertIn("--request", cli("--schema", schema, ok=False))
            args = ("--schema", schema, "--request", "List tags.")
            report = json.loads(cli(*args))
            self.assertEqual(
                report["proposal_before_tokenization"],
                '{"name": "lookup", "arguments": {"tags": [',
            )
            for bad in [
                "{}",
                "[]",
                '{"name":"a","name":"b"}',
                '{"name":"f","parameters":{"properties":{"a":{"type":[]}}}}',
                '{"name":"f","parameters":{"properties":{},"required":["a"]}}',
                '{"name":"f","parameters":{"properties":{},"n":NaN}}',
            ]:
                schema.write_text(bad)
                self.assertIn("error:", cli(*args, ok=False))


class SelectedTool(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.file = Path(folder) / "selected.json"
        self.tool = dict(
            name="weather",
            description="Forecast by city.",
            inputSchema=dict(
                type="object",
                properties=dict(optional=dict(type="number"), city=dict(type="string")),
                required=["city"],
            ),
            outputSchema=dict(
                type="object", properties=dict(temperature=dict(type="number"))
            ),
            _meta={"marker": "drop_this_value"},
            title="display_only",
        )
        self.file.write_text(json.dumps(self.tool))
        self.args = ("--mcp-tool", self.file, "--request", "Weather in Lima?")

    def test_equivalent_input_without_server_metadata(self):
        raw = cli(*self.args)
        for token in ("outputSchema", "drop_this_value", "display_only", "_meta"):
            self.assertNotIn(token, raw)
        report = json.loads(raw)
        self.assertEqual(
            report["proposal_before_tokenization"],
            '{"name": "weather", "arguments": {"city": "',
        )
        self.file.write_text(
            json.dumps(
                dict(
                    name=self.tool["name"],
                    description=self.tool["description"],
                    parameters=self.tool["inputSchema"],
                )
            )
        )
        self.assertEqual(cli("--schema", *self.args[1:]), raw)

    def test_object_without_properties(self):
        tool = dict(
            name="clock", inputSchema=dict(type="object", additionalProperties=False)
        )
        self.file.write_text(json.dumps(tool))
        report = json.loads(
            cli("--mcp-tool", self.file, "--request", "-", text="Local time?")
        )
        self.assertEqual(
            report["proposal_before_tokenization"], '{"name": "clock", "arguments": {}}'
        )

    def test_refuse_ambiguous_schema_or_catalog(self):
        self.assertIn("--request", cli("--mcp-tool", self.file, ok=False))
        self.assertIn("not allowed", cli(*self.args, "--schema", self.file, ok=False))
        self.assertIn("not allowed", cli(*self.args, "--csv", ok=False))
        for bad in (
            dict(result=dict(tools=[self.tool])),
            [self.tool],
            dict(self.tool, parameters=self.tool["inputSchema"]),
            dict(self.tool, inputSchema=dict(type="array")),
            dict(self.tool, inputSchema=dict(type="object", required=["missing"])),
            dict(self.tool, description=5),
        ):
            self.file.write_text(json.dumps(bad))
            self.assertIn("error:", cli(*self.args, ok=False))


class LocalPair(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        self.verify = self.enterContext(patch.object(example.assets, "manifest"))
        self.enterContext(
            patch.object(example.assets, "paths", return_value=("target", "draft"))
        )
        self.enterContext(patch.object(device, "exclusive", side_effect=nullcontext))
        self.warm = self.enterContext(patch.object(device, "warmup"))
        self.prompt = [101, 102]
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "prepared"
        tokenizer.encode.side_effect = (
            lambda text, **kw: self.prompt if text == "prepared" else [7, 8, 9]
        )
        tokenizer.decode.return_value = "same text"
        self.engine = SimpleNamespace(
            mx=Mock(),
            block_size=16,
            max_context=4096,
            window=1024,
            generate=Mock(side_effect=self.generate),
            tokenizer=tokenizer,
            eos={0, 1},
        )
        self.load = self.enterContext(
            patch.object(engine, "Engine", return_value=self.engine)
        )
        self.eos = 0
        self.row = example.make_case(False, None, None)

    def generate(self, prompt, method, hint, limit, stops, start):
        self.assertEqual(prompt, self.prompt)
        self.assertEqual(hint, [7, 8, 9] if method == "schema" else [])
        eos = self.eos if method == "schema" else 0
        return dict(
            ids=[7, 8, 9, eos],
            log=[
                ["prefill", [], [7], 0, 1, 0, 1],
                [method, [8, 9], [8, 9, eos], 2, 3, 16, 2],
            ],
        )

    def test_two_device_trials_and_exact_ids(self):
        out = io.StringIO()
        with redirect_stdout(out):
            example.main(["--model", "g4_12", "--run", "--root", "cache"])
        data = json.loads(out.getvalue())
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
        self.verify.assert_called_once_with("g4_12", Path("cache"))
        self.load.assert_called_once_with("target", "draft")
        self.warm.assert_called_once_with(self.engine)
        self.assertEqual(self.engine.generate.call_count, 2)
        self.assertEqual(data["input_ids"], self.prompt)
        self.assertTrue(data["same_output_ids"])
        self.assertEqual(data["schema_ids_including_anchor"], [7, 8, 9])
        self.assertEqual(data["methods"]["dflash"]["dflash_calls"], 1)
        schema = data["methods"]["schema"]
        self.assertEqual(schema["first_source"], "schema")
        self.assertEqual(schema["first_accepted_ids"], [8, 9])
        self.assertEqual(schema["accepted_tokens"], 2)
        self.assertEqual(schema["dflash_calls"], 0)
        self.assertEqual(schema["target_passes_including_prefill"], 2)
        self.assertTrue(schema["reached_eos"])

    def test_different_eos_same_visible_text(self):
        self.eos = 1
        report = example.compare(self.row, "g4_12", Path("cache"))
        self.assertFalse(report["same_output_ids"])
        self.assertEqual(
            report["methods"]["dflash"]["text"], report["methods"]["schema"]["text"]
        )

    def test_csv_uses_its_own_budget(self):
        self.prompt = [1] * (1024 - 256)
        row = example.make_case(True, None, None)
        report = example.compare(row, "g4_31", Path("cache"))
        self.assertTrue(report["same_output_ids"])
        self.assertEqual(
            [c.args[3] for c in self.engine.generate.call_args_list], [256, 256]
        )
        self.engine.tokenizer.encode.assert_any_call(
            "source,target,weight\n", add_special_tokens=False
        )
        self.prompt.append(1)
        with self.assertRaisesRegex(ValueError, "1024-token"):
            example.compare(row, "g4_31", Path("cache"))

    def test_reject_unverified_assets_before_load(self):
        self.verify.side_effect = ValueError("changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            example.compare(self.row, "g4_12", Path("cache"))
        self.load.assert_not_called()

    def test_wrong_block_width_rejected_before_warmup(self):
        with self.assertRaisesRegex(ValueError, "verification width"):
            example.compare(self.row, "llama_8", Path("cache"))
        self.warm.assert_not_called()

    def test_gemma_window_includes_output_budget(self):
        self.prompt = [1] * (1024 - 96 + 1)
        with self.assertRaisesRegex(ValueError, "1024-token"):
            example.compare(self.row, "g4_12", Path("cache"))
        self.warm.assert_not_called()
        self.engine.generate.assert_not_called()
        self.prompt.pop()
        self.assertTrue(
            example.compare(self.row, "g4_12", Path("cache"))["same_output_ids"]
        )

    def test_fallback_uses_actual_verification_and_handles_immediate_eos(self):
        event = dict(
            prompt_sha=example.cases.digest(self.prompt),
            prompt_len=2,
            text="",
            ids=[0],
            done=True,
            ns=10,
            log=[["prefill", [], [0], 0, 1, 0, 1]],
        )
        self.assertIsNone(example.summary(event, self.prompt)["first_source"])
        event.update(
            ids=[7, 8, 0],
            log=[
                ["prefill", [], [7], 0, 1, 0, 1],
                ["dflash", [8, 9], [8, 0, 1], 1, 2, 16, 2],
            ],
        )
        info = example.summary(event, self.prompt)
        self.assertEqual(info["first_source"], "dflash")
        self.assertEqual(info["first_accepted_ids"], [8])
        event.update(ids=[7, 8, 9], done=False)
        event["log"][-1] = ["dflash", [8, 9], [8, 9, 0], 2, 2, 3, 2]
        self.assertFalse(example.summary(event, self.prompt)["reached_eos"])
        with self.assertRaisesRegex(ValueError, "input changed"):
            example.summary(event, [777, 888])


if __name__ == "__main__":
    unittest.main()
