"""Re-decode accepted JSONL.GZ logs from raw IDs without MLX or transformers.

Example from the package root:
    python code/decode_audit.py --model q35_4 --tokenizer cache/tokenizer.json \
        accepted/events.jsonl.gz ...
Only pass the selected attempts. Block selection and schedule are checked
separately in verify.py. The CLI reads a single model per invocation.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import tokenizers

META = Path(__file__).resolve().parents[1] / "data" / "models.json"
VERSION = "0.23.3"


def _token_id(value):
    return type(value) is int and 0 <= value <= 0xFFFFFFFF


def check_text(tokenizer, row, stops):
    """Raise ValueError on any EOS, ID or text mismatch. Return True on success.

    Use tokenizers.Tokenizer (not a wrapper). Its decoder may silently drop IDs
    absent from the vocabulary, so reject them before comparing any strings.
    Do not remove BOS, padding, internal markers, whitespace or punctuation.
    """
    stops = frozenset(stops)
    if not stops or not all(_token_id(i) for i in stops):
        raise ValueError("Invalid stop set")
    ids, done, text = row["ids"], row["done"], row["text"]
    if not isinstance(ids, list) or not ids or not all(_token_id(t) for t in ids):
        raise ValueError("Expected nonempty list of unsigned integer IDs")
    if type(done) is not bool or done != (ids[-1] in stops):
        raise ValueError("Terminal ID disagrees with done")
    if not stops.isdisjoint(ids[:-1]):
        raise ValueError("Continuation after EOS")
    if any(tokenizer.id_to_token(t) is None for t in ids):
        raise ValueError("Unknown ID in tokenizer vocabulary")
    decoded = tokenizer.decode(ids[:-1] if done else ids, skip_special_tokens=False)
    if not isinstance(text, str) or text != decoded:
        raise ValueError("Raw decoded text mismatch")
    return True


def _unique(items):
    fields = dict(items)
    if len(fields) != len(items):
        raise ValueError("Repeated JSON key")
    return fields


def audit(model, tokenizer_path, archives, metadata=META):
    """Return deterministic counts and input hashes without storing model output."""
    if tokenizers.__version__ != VERSION:
        raise ValueError(f"Expected tokenizers=={VERSION}")
    config = json.loads(Path(metadata).read_bytes(), object_pairs_hook=_unique)[model]
    stops = config["eos"]
    if (
        not stops
        or not all(_token_id(i) for i in stops)
        or len(set(stops)) != len(stops)
    ):
        raise ValueError("Invalid EOS metadata")
    raw = Path(tokenizer_path).read_bytes()
    expected = config["files"]["target/tokenizer.json"]
    actual = sha256(raw).hexdigest()
    if len(raw) != expected["bytes"] or actual != expected["sha256"]:
        raise ValueError("Tokenizer does not match model metadata")
    tokenizer = tokenizers.Tokenizer.from_buffer(raw)
    if any(tokenizer.id_to_token(i) is None for i in stops):
        raise ValueError("Unknown EOS in metadata")
    paths = [Path(p).resolve() for p in archives]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Expected a nonempty list of distinct archives")

    n = num_ids = 0
    terminals = Counter()
    files = []
    seen = set()
    for path in sorted(paths):
        lines = 0
        digest = sha256()
        with gzip.open(path, "rb") as f:
            for lines, line in enumerate(f, 1):
                digest.update(line)
                try:
                    row = json.loads(line, object_pairs_hook=_unique)
                    if (
                        row["model"] != model
                        or not isinstance(row["id"], str)
                        or not row["id"]
                    ):
                        raise ValueError("Wrong model or missing case ID")
                    check_text(tokenizer, row, stops)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{lines}: {exc}") from exc
                if row["done"]:
                    terminals[row["ids"][-1]] += 1
                num_ids += len(row["ids"])
        checksum = digest.hexdigest()
        if not lines or checksum in seen:
            raise ValueError(f"{path}: empty or duplicate archive")
        seen.add(checksum)
        files.append({"rows": lines, "jsonl_sha256": checksum})
        n += lines
    return {
        "model": model,
        "tokenizers": VERSION,
        "tokenizer_sha256": actual,
        "eos": sorted(stops),
        "rows": n,
        "ids": num_ids,
        "stopped": {str(i): terminals[i] for i in sorted(stops)},
        "unfinished": n - terminals.total(),
        "files": sorted(files, key=lambda item: item["jsonl_sha256"]),
    }


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=META)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args(argv)
    print(
        json.dumps(
            audit(args.model, args.tokenizer, args.archives, args.metadata),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
