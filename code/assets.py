"""Pinned targets and drafters. No fetching unless explicitly requested."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "protocol/weights.json"
CACHE = Path.home() / ".cache/tool-argument-research"
SOURCE = ("q35_4", "q35_9", "q35_27")
MODELS = (*SOURCE, "g4_12", "g4_31", "llama_8", "q3_4", "q3_8")
FAMILIES = {m: m.split("_")[0] for m in MODELS}
KNOWN = ("bfcl", "graph_csv", "graph_json", "graph_dot")
SUITES = (*KNOWN, "graph_xml", "graph_text", "sql_fixed", "sql_variable")


def check(ok, *details):
    if not ok:
        raise ValueError(" ".join(map(str, details)))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value, *, lines=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        "".join(compact(row) + "\n" for row in value)
        if lines
        else json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    from write_once import write_text

    write_text(path, data)


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def block_width(model):
    check(model in MODELS, "unknown model", model)
    return 10 if model == "llama_8" else 16


def index():
    check(
        sha(INDEX)
        == "7ad2391bff08fa85a0a02f400ea3c331716bfe59e45cabc8e1499cc1fed378f4",
        "weight index",
    )
    result = read(INDEX)
    check(set(result) == set(MODELS), "catalog")
    return result


def paths(model, root=CACHE):
    meta = index()[model]
    return tuple(
        (
            root / spec["repo"].split("/")[-1] / spec["ref"]
            if model.startswith("q3_")
            else root / "transfer-886" / model / role
        )
        for role, spec in ((k, meta[k]) for k in ("target", "draft"))
    )


def single(path, meta):
    size = path.stat().st_size
    check(size == meta.get("bytes", size), "size", path)
    h = sha(path)
    expected = meta.get("lfs") or meta.get("sha256")
    if expected:
        check(h == expected, "weight hash", path)
    else:
        blob = b"blob %d\0" % size + path.read_bytes()
        check(
            hashlib.sha1(blob, usedforsecurity=False).hexdigest() == meta["git"],
            "metadata hash",
            path,
        )
    return dict(bytes=size, sha256=h)


def manifest(model, root=CACHE, *, small=False):
    result = {}
    meta = index()[model]
    for d, role in zip(paths(model, root), ("target", "draft"), strict=True):
        expected = meta[role]["files"]
        if not small:
            actual = {
                p.name
                for p in d.iterdir()
                if p.is_file()
                and p.suffix
                in (".safetensors", ".json", ".txt", ".model", ".jinja", ".py")
            }
            check(actual == set(expected), model, role, sorted(actual ^ set(expected)))
        for name, spec in expected.items():
            if not small or not name.endswith(".safetensors"):
                result[f"{role}/{name}"] = single(d / name, spec)
    return result


def fetch(blobs: Iterable[tuple[Path, str, dict]], workers):
    def one(item):
        path, url, spec = item
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_name(path.name + ".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--connect-timeout",
                    "20",
                    "--speed-time",
                    "60",
                    "--speed-limit",
                    "2048",
                    "--retry",
                    "5",
                    "-C",
                    "-",
                    url,
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            single(tmp, spec)
            os.link(tmp, path)
            tmp.unlink()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, blobs))


def main():
    p = ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root", type=Path, default=CACHE)
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--download", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    catalog = index()
    if args.download:
        blobs = []
        for model in args.models:
            for d, role in zip(
                paths(model, args.root), ("target", "draft"), strict=True
            ):
                m = catalog[model][role]
                for file, spec in m["files"].items():
                    url = (
                        f"https://huggingface.co/{m['repo']}/resolve/{m['ref']}/{file}"
                    )
                    blobs.append((d / file, url, spec))
        fetch(blobs, args.workers)
    for model in args.models:
        m = manifest(model, args.root)
        dst = args.out / f"{model}.json"
        if dst.exists():
            check(read(dst) == m, dst)
        else:
            write(dst, m)
        print(model, len(m), sum(item["bytes"] for item in m.values()), flush=True)


if __name__ == "__main__":
    main()
