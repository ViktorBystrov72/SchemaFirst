"""Deterministic EOS and decoding checks with an in-memory synthetic tokenizer."""

from contextlib import redirect_stdout
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from tokenizers import Tokenizer, decoders, models

import decode_audit as audit


def tokenizer():
    ids = {"  a": 0, "\u0431\n": 1, "<mark>": 2, "<eos>": 3, "<end>": 4, " .": 5}
    tok = Tokenizer(models.WordLevel(ids))
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens(["<mark>", "<eos>", "<end>"])
    return tok


def record(ids, text, done=True):
    return dict(id="case", model="demo", ids=ids, text=text, done=done)


class DecodeAudit(TestCase):
    def setUp(self):
        self.tokenizer = tokenizer()
        self.stops = {3, 4}

    def test_stops_markers_and_whitespace(self):
        for row in [
            record([3], ""),
            record([0, 2, 1, 3], "  a<mark>\u0431\n"),
            record([0, 5, 4], "  a ."),
            record([0, 1], "  a\u0431\n", False),
            record([2], "<mark>", False),
        ]:
            self.assertTrue(audit.check_text(self.tokenizer, row, self.stops))

    def test_eos_and_id_failures(self):
        for row in [
            record([], "", False),
            record([3, 4], "<eos>"),
            record([0, 4, 1], "  a<end>\u0431\n", False),
            record([0, 4], "  a", False),
            record([0, 1], "  a\u0431\n", True),
            record([3], "", 1),
            record([False, 3], "  a"),
            record([0.0, 3], "  a"),
            record([-1, 3], ""),
            record([2**32, 3], ""),
            record([6, 3], ""),
        ]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                audit.check_text(self.tokenizer, row, self.stops)
        for stops in ([], [True], [-1]):
            with self.assertRaises(ValueError):
                audit.check_text(self.tokenizer, record([3], ""), stops)

    def test_exact_text(self):
        for row in [
            record([0, 2, 1, 3], "  a\u0431\n"),
            record([0, 1, 3], "a\u0431\n"),
            record([0, 1, 3], "  a\u0431"),
            record([0, 5, 4], "  a."),
            record([0, 4], "  a<end>"),
            record([0, 1], "  a", False),
        ]:
            with (
                self.subTest(row=row),
                self.assertRaisesRegex(ValueError, "decoded text"),
            ):
                audit.check_text(self.tokenizer, row, self.stops)

    def run_cli(self, streams, *, mismatch=False, eos=(3, 4)):
        data = self.tokenizer.to_str().encode()
        entry = {"bytes": len(data), "sha256": sha256(data).hexdigest()}
        meta = {"demo": {"files": {"target/tokenizer.json": entry}, "eos": eos}}
        payloads = {
            "tokenizer.json": data + (b" " if mismatch else b""),
            "meta.json": json.dumps(meta).encode(),
        }
        args = [
            "--model",
            "demo",
            "--metadata",
            "meta.json",
            "--tokenizer",
            "tokenizer.json",
            *streams,
        ]
        output = io.StringIO()

        def read(path):
            return payloads[path.name]

        def archive(path, mode):
            raw = streams[path.name]
            return gzip.GzipFile(fileobj=io.BytesIO(gzip.compress(raw)), mode=mode)

        with (
            patch.object(Path, "read_bytes", read),
            patch.object(gzip, "open", archive),
            redirect_stdout(output),
        ):
            audit.main(args)
        return json.loads(output.getvalue())

    def test_streams(self):
        first = (
            json.dumps(record([0, 2, 3], "  a<mark>"))
            + "\n"
            + json.dumps(record([4], ""))
            + "\n"
        ).encode()
        second = json.dumps(record([1], "\u0431\n", False)).encode()
        result = self.run_cli({"a.gz": first, "b.gz": second})
        self.assertEqual(result["rows"], 3)
        self.assertEqual(result["ids"], 5)
        self.assertEqual(result["stopped"], {"3": 1, "4": 1})
        self.assertEqual(result["unfinished"], 1)
        self.assertEqual(
            {x["jsonl_sha256"] for x in result["files"]},
            {sha256(s).hexdigest() for s in (first, second)},
        )

    def test_stream_rejections(self):
        good = json.dumps(record([0, 3], "  a")).encode()
        for streams in [
            {"a.gz": b""},
            {"a.gz": good, "b.gz": good},
            {"a.gz": good.replace(b"demo", b"other")},
            {"a.gz": good.replace(b'"id":', b'"id":"foo","id":')},
            {"a.gz": b"{invalid}"},
        ]:
            with self.assertRaises(ValueError):
                self.run_cli(streams)
        with self.assertRaisesRegex(ValueError, "a.gz:2:"):
            self.run_cli({"a.gz": good + b"\n" + good.replace(b"  a", b"a")})
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.run_cli({"a.gz": good}, mismatch=True)
        for stops in ([], [3, 3], [3, 99]):
            with self.assertRaises(ValueError):
                self.run_cli({"a.gz": good}, eos=stops)
        with (
            patch.object(audit.tokenizers, "__version__", "0.0.0"),
            self.assertRaises(ValueError),
        ):
            self.run_cli({"a.gz": good})
