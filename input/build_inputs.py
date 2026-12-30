"""Build and verify the 994 paired inputs for the SchemaFirst transfer study."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
from random import Random
from urllib.request import urlopen

REVISION = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
BASE_URL = (
    f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{REVISION}/"
    "berkeley-function-call-leaderboard/bfcl_eval/data/"
)
DEFAULT_CACHE = Path.home() / ".cache" / "schemafirst" / "bfcl" / REVISION
SOURCES = {
    "BFCL_v4_simple_python.json": (
        283274,
        "82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991",
    ),
    "possible_answer/BFCL_v4_simple_python.json": (
        63627,
        "90cd5bc653690ee8e459b5b3f3fc9458606f7f3fcbf795bb51b7dc581f8c86dc",
    ),
    "BFCL_v4_live_simple.json": (
        260140,
        "1af2ac87dca47556db7b7e37e51e28b459a38b594e3c7b3c792b4903598ca0c4",
    ),
    "possible_answer/BFCL_v4_live_simple.json": (
        46972,
        "fec9cfa9744a936f9126981e85a2023da1e63e273eafebc81923a1162fad70ce",
    ),
}
OUTPUTS = {
    "requests.jsonl": (
        716754,
        "63583d99693f5827c8a046fbef16034bba4b6973ae81f2ddd47e3410266d1580",
    ),
    "answers.jsonl": (
        185779,
        "a5847fa4a5f878be214e0c2431b5abefc312a7139d0ee4d135933be58f858fe3",
    ),
}
SPLITS = {"simple_python": (400, 166), "live_simple": (258, 53)}
ALIASES = {"dict": "object", "float": "number", "tuple": "array"}
SCALARS = {
    "integer": (int,),
    "string": (str,),
    "number": (int, float),
    "float": (int, float),
}
SEED = 8862901
GRAPH_FORMATS = {
    "dot": (
        'DOT, starting with "digraph G {" and ending with "}". Each edge is '
        "written like A -> B [weight=3]; with no separate node declarations."
    ),
    "csv": "CSV with header source,target,weight and one row per edge.",
    "xml": (
        'XML in the form <graph directed="true"><edge source="A" target="B" '
        'weight="3"/></graph> with one edge element per edge and no declaration.'
    ),
    "json": (
        'JSON in the form {"directed": true, "edges": [{"source": "A", '
        '"target": "B", "weight": 3}]} with one object per edge.'
    ),
    "text": (
        "plain text with one line per edge like A to B costs 3. "
        "Start directly with the first node identifier, without a header."
    ),
}
COLUMNS = (
    ["shipment_id", "city", "weight"],
    ["city", "weight"],
    ["priority", "shipment_id"],
    ["weight", "priority", "city"],
)
SQL = (
    "Generate just one SQL SELECT statement over shipments(shipment_id, city, weight, priority). "
    "Use plain column names with no aliases, quote the city with single quotes, use >= for the weight "
    "threshold, put the city condition before the weight condition joined by AND, and end with a semicolon. "
    "Do not add ordering, a limit, Markdown or commentary. "
)
SUITES = {
    "bfcl": 658,
    **{"graph_" + fmt: 48 for fmt in GRAPH_FORMATS},
    "sql_fixed": 48,
    "sql_variable": 48,
}


def encode(value, *, sort=False):
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=sort,
    ).encode("utf-8")


def check_bytes(data, expected, name):
    if (len(data), sha256(data).hexdigest()) != expected:
        raise ValueError(f"Unexpected size or SHA-256 for {name}")


def read_verified(path, expected):
    with path.open("rb") as f:
        data = f.read(expected[0] + 1)
    check_bytes(data, expected, path.name)
    return data


def read_source(name, cache, download):
    expected = SOURCES[name]
    path = cache / name.replace("/", "_")
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"Missing {path}. Use --download to populate the cache."
            )
        with urlopen(BASE_URL + name, timeout=45) as response:
            data = response.read(expected[0] + 1)
        check_bytes(data, expected, name)
        cache.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    rows = {}
    for line in read_verified(path, expected).splitlines():
        if line.strip():
            row = json.loads(line)
            if row["id"] in rows:
                raise ValueError(f"Duplicate ID in {name}")
            rows[row["id"]] = row
    return rows


def normalize(value):
    if isinstance(value, list):
        return [normalize(v) for v in value]
    if not isinstance(value, dict):
        return value
    result = {k: normalize(v) for k, v in value.items()}
    if isinstance(result.get("type"), str):
        result["type"] = ALIASES.get(result["type"], result["type"])
    return result


def priority(schema, gold):
    """Reproduce historical ordering. This flag never enters an input record."""
    params = schema["parameters"]
    seen = {}
    for name in params.get("required", []):
        kind = params["properties"].get(name, {}).get("type")
        options = gold.get(name, [])
        if len(options) != 1 or type(options[0]) not in SCALARS.get(kind, ()):
            continue
        item = options[0]
        if item == "":
            continue
        if kind in seen and seen[kind] != item:
            return True
        seen[kind] = item
    return False


def bfcl(cache, download):
    rows = []
    for index, (split, (size, first)) in enumerate(SPLITS.items()):
        filename = f"BFCL_v4_{split}.json"
        questions = read_source(filename, cache, download)
        answers = read_source("possible_answer/" + filename, cache, download)
        if len(questions) != size or questions.keys() != answers.keys():
            raise ValueError(f"Unexpected IDs in {split}")
        count = 0
        for uid, row in questions.items():
            (messages,) = row["question"]
            (function,) = row["function"]
            (truth,) = answers[uid]["ground_truth"]
            if set(truth) != {function["name"]}:
                raise ValueError(f"Unexpected reference function in {split}")
            gold = truth[function["name"]]
            if not isinstance(gold, dict) or not all(
                isinstance(v, list) for v in gold.values()
            ):
                raise ValueError(f"Unexpected options in {split}")
            schema = normalize(function)
            group = sha256(encode(schema, sort=True)).hexdigest()
            request = dict(
                id=uid, kind="single", suite="bfcl", messages=messages, catalog=[schema]
            )
            answer = dict(id=uid, group=group, source=split, gold=gold)
            earlier = priority(function, gold)
            count += earlier
            rank = sha256(("role-binding-v1:" + uid).encode()).digest()
            rows.append(((not earlier, index, rank), request, answer))
        if count != first:
            raise ValueError(f"Unexpected ordering stratum in {split}")
    for _, request, answer in sorted(rows, key=lambda x: x[0]):
        yield request, answer


def graphs():
    rng = Random(SEED + 14)
    for i in range(48):
        length = (2, 4, 7)[i % 3]
        nodes = rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", length + 1)
        if i % 4 == 0:
            nodes = ["A", *[name for name in nodes if name != "A"][:length]]
        cycle = bool(i % 2)
        if cycle:
            nodes[-1] = nodes[0]
        edges = [
            [a, b, rng.randrange(1, 95)]
            for a, b in zip(nodes[:-1], nodes[1:], strict=True)
        ]
        text = " ".join(f"From {a} to {b}, the cost is {w}." for a, b, w in edges)
        for fmt, spec in GRAPH_FORMATS.items():
            uid = f"{fmt}-{i:02}"
            request = dict(
                id=uid,
                kind="graph",
                suite="graph_" + fmt,
                catalog=[],
                format=fmt,
                instruction=(
                    f"Write the specified directed weighted graph as {spec} "
                    "Keep the given edge order. Do not add commentary or Markdown fences."
                ),
                messages=[dict(role="user", content=text)],
            )
            yield request, dict(id=uid, group=f"graph-{i:02}", edges=edges, cycle=cycle)


def queries():
    rng = Random(SEED + 61)
    cities = "Oslo Hanoi Lisbon Chicago Riga Bristol Antalya Tokyo Madrid".split()
    for i in range(48):
        city = rng.choice(cities)
        weight = rng.randrange(10, 8800)
        for mode in ("fixed", "variable"):
            fixed = mode == "fixed"
            columns = COLUMNS[0 if fixed else i % 4]
            instruction = SQL + (
                "Always select shipment_id, city, weight in this order."
                if fixed
                else "Select just the columns requested by the user, in the given order."
            )
            uid = f"sql-{mode}-{i}"
            text = f"List {', '.join(columns)} for shipments weighing at least {weight} and going to {city}."
            request = dict(
                id=uid,
                suite="sql_" + mode,
                kind="sql",
                instruction=instruction,
                catalog=[],
                messages=[dict(role="user", content=text)],
            )
            expected = dict(columns=columns, city=city, threshold=weight)
            yield request, dict(id=uid, group=f"sql-{i}", expected=expected)


def serialize(pairs):
    requests, answers = zip(*pairs, strict=True)
    ids = [r["id"] for r in requests]
    if ids != [a["id"] for a in answers] or len(set(ids)) != len(ids):
        raise ValueError("Mismatched or duplicate IDs")
    if Counter(r["suite"] for r in requests) != SUITES:
        raise ValueError("Unexpected suite sizes")
    result = {
        "requests.jsonl": b"".join(encode(r) + b"\n" for r in requests),
        "answers.jsonl": b"".join(encode(r) + b"\n" for r in answers),
    }
    for name, data in result.items():
        check_bytes(data, OUTPUTS[name], name)
    return result


def build(out, cache, download=False):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output directory. Already present: {out}")
    if cache.resolve().is_relative_to(out.resolve()):
        raise ValueError("Keep the source cache outside the output directory")
    data = serialize(chain(bfcl(cache, download), graphs(), queries()))
    out.mkdir(parents=True)
    for name, payload in data.items():
        with (out / name).open("xb") as f:
            f.write(payload)


def verify(folder):
    for name, expected in OUTPUTS.items():
        read_verified(folder / name, expected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="Create this new directory")
    action.add_argument("--verify", type=Path, help="Check an existing pair offline")
    parser.add_argument(
        "--cache",
        type=Path,
        help="BFCL cache (default: ~/.cache/schemafirst/bfcl/<revision>)",
    )
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing BFCL files from GitHub"
    )
    args = parser.parse_args(argv)
    if args.verify and (args.download or args.cache):
        parser.error("--verify reads only the two generated files")
    folder = args.out or args.verify
    try:
        if args.out:
            build(args.out, args.cache or DEFAULT_CACHE, args.download)
        verify(folder)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for name, (_, digest) in OUTPUTS.items():
        print(f"{digest}  {name}")


if __name__ == "__main__":
    main()
