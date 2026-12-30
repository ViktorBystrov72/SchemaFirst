"""Offline tests for the input builder. All BFCL-like rows here are artificial."""

from hashlib import sha256
import io
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import build_inputs as builder


def checksum(data):
    return len(data), sha256(data).hexdigest()


def paired_hash(rows):
    return sha256(
        b"".join(builder.encode(x) + b"\n" for pair in rows for x in pair)
    ).hexdigest()


def dummy_function(kind="integer"):
    return {
        "name": "f",
        "parameters": {
            "type": "dict",
            "required": ["a", "b"],
            "properties": {"a": {"type": kind}, "b": {"type": kind}},
        },
    }


class Records(unittest.TestCase):
    def test_normalize_nested_types_without_touching_descriptions(self):
        schema = {
            "type": "dict",
            "description": "float",
            "x": [{"type": "tuple", "items": {"type": "float"}}],
        }
        normalized = builder.normalize(schema)
        self.assertEqual(schema["type"], "dict")
        self.assertEqual(
            normalized,
            {
                "type": "object",
                "description": "float",
                "x": [{"type": "array", "items": {"type": "number"}}],
            },
        )
        self.assertEqual(
            builder.normalize({"type": {"type": "dict"}}), {"type": {"type": "object"}}
        )

    def test_priority_uses_source_types_and_single_nonempty_values(self):
        fn = dummy_function()
        self.assertTrue(builder.priority(fn, {"a": [2], "b": [1]}))
        for other in ([], [2], [True], [1.0], ["1"], [1, 3]):
            self.assertFalse(builder.priority(fn, {"a": [2], "b": other}))
        self.assertFalse(
            builder.priority(dummy_function("string"), {"a": ["x"], "b": [""]})
        )
        fn = dummy_function("number")
        fn["parameters"]["properties"]["b"]["type"] = "float"
        self.assertFalse(builder.priority(fn, {"a": [3.5], "b": [7.5]}))

    def test_join_by_id_and_remove_answer_fields(self):
        rows = {
            i: dict(
                id=i,
                question=[[dict(role="user", content="m")]],
                function=[dummy_function()],
            )
            for i in "xy"
        }
        keys = {
            "y": dict(ground_truth=[dict(f=dict(a=[2], b=[1]))]),
            "x": dict(ground_truth=[dict(f=dict(a=[0], b=[]))]),
        }
        with (
            patch.dict(builder.SPLITS, {"s": (2, 1)}, clear=True),
            patch.object(builder, "read_source", side_effect=[rows, keys]),
        ):
            result = list(builder.bfcl(None, False))
        self.assertEqual([r["id"] for r, a in result], ["y", "x"])
        for request, answer in result:
            self.assertEqual(
                set(request), {"id", "kind", "catalog", "suite", "messages"}
            )
            self.assertEqual(request["catalog"], [builder.normalize(dummy_function())])
            self.assertEqual(
                answer["gold"], keys[request["id"]]["ground_truth"][0]["f"]
            )
            self.assertEqual(request["id"], answer["id"])

    def test_changed_join_or_function_fails(self):
        row = dict(id="x", question=[[]], function=[dummy_function()])
        for answers in ({}, {"x": dict(ground_truth=[{"g": {}}])}):
            with (
                patch.dict(builder.SPLITS, {"s": (1, 0)}, clear=True),
                patch.object(builder, "read_source", side_effect=[{"x": row}, answers]),
                self.assertRaises(ValueError),
            ):
                list(builder.bfcl(None, False))

    def test_graphs(self):
        pairs = list(builder.graphs())
        self.assertEqual(len(pairs), 240)
        self.assertEqual(
            paired_hash(pairs),
            "c8e7c2965362f2088fb9b2570633abcade4a56bf75eb47efe12ac3d9e0d8be46",
        )
        for i in range(48):
            block = pairs[5 * i : 5 * i + 5]
            self.assertEqual(
                [r["format"] for r, _ in block], ["dot", "csv", "xml", "json", "text"]
            )
            self.assertEqual(len({builder.encode(a["edges"]) for _, a in block}), 1)
            self.assertEqual(len({builder.encode(r["messages"]) for r, _ in block}), 1)
            edges = block[0][1]["edges"]
            self.assertEqual(len(edges), (2, 4, 7)[i % 3])
            self.assertEqual(edges[0][0] == edges[-1][1], bool(i % 2))

    def test_sql(self):
        pairs = list(builder.queries())
        self.assertEqual(len(pairs), 96)
        self.assertEqual(
            paired_hash(pairs),
            "5d72b11900b25cd393447a5be0664ad7317201007dd57d9b061cda1fb1925bbb",
        )
        for i in range(48):
            x, y = (a["expected"] for _, a in pairs[2 * i : 2 * i + 2])
            self.assertEqual({**x, "columns": y["columns"]}, y)
            self.assertEqual(x["columns"] == y["columns"], i % 4 == 0)

    def test_reject_duplicate_or_misaligned_ids(self):
        row = next(builder.graphs())
        with self.assertRaisesRegex(ValueError, "duplicate IDs"):
            builder.serialize([row, row])
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            builder.serialize([(row[0], {"id": "y"})])
        with self.assertRaisesRegex(ValueError, "suite sizes"):
            builder.serialize([row])


class Files(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cache = self.root / "cache"
        self.out = self.root / "data"
        self.name = next(iter(builder.SOURCES))
        self.payload = builder.encode(dict(id="x")) + b"\n"
        self.enterContext(
            patch.dict(builder.SOURCES, {self.name: checksum(self.payload)})
        )
        self.net = self.enterContext(patch.object(builder, "urlopen"))

    def test_download_then_offline(self):
        self.net.return_value = io.BytesIO(self.payload)
        cached = builder.read_source(self.name, self.cache, True)
        self.assertEqual(cached, {"x": {"id": "x"}})
        for flag in (False, True):
            self.assertEqual(builder.read_source(self.name, self.cache, flag), cached)
        self.net.assert_called_once_with(builder.BASE_URL + self.name, timeout=45)

    def test_bad_download_never_enters_cache(self):
        for payload in (
            self.payload[:-1],
            self.payload + b" ",
            self.payload.replace(b"x", b"z"),
        ):
            self.net.return_value = io.BytesIO(payload)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                builder.build(self.out, self.cache, True)
            self.assertFalse((self.cache / self.name).exists())
            self.assertFalse(self.out.exists())

    def test_bad_cache_is_never_replaced(self):
        self.cache.mkdir()
        path = self.cache / self.name
        path.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            builder.build(self.out, self.cache, True)
        self.net.assert_not_called()
        self.assertEqual(path.read_bytes(), b"bad")
        self.assertFalse(self.out.exists())

    def test_bad_output_or_missing_cache_precedes_network(self):
        with self.assertRaises(FileNotFoundError):
            builder.build(self.out, self.cache)
        with self.assertRaises(ValueError):
            builder.build(self.out, self.out / "cache", True)
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            builder.build(self.out, self.cache, True)
        self.net.assert_not_called()
        self.assertFalse(self.cache.exists())

    def test_verify_checks_both_files(self):
        fake = {k: checksum(self.payload) for k in builder.OUTPUTS}
        with patch.dict(builder.OUTPUTS, fake):
            for name in fake:
                (self.root / name).write_bytes(self.payload)
            builder.verify(self.root)
            for name in fake:
                (self.root / name).write_bytes(self.payload + b" ")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    builder.verify(self.root)
                (self.root / name).write_bytes(self.payload)

    def test_cli_rejects_missing_cache_and_conflicting_flags(self):
        for args, expected in [
            (["--out", "data", "--cache", "cache"], "Missing"),
            (["--verify", "data", "--download"], "reads only"),
            (["--verify", "data", "--out", "data"], "not allowed"),
        ]:
            result = subprocess.run(
                [sys.executable, "-I", "-B", builder.__file__, *args],
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(expected, result.stderr)
            self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
