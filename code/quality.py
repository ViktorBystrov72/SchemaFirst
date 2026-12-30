"""Offline scoring for the cross-family trial. Never execute calls or SQL."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from cases import DATA, digest, group, load_cases, read_pinned

ANSWER_SHA256 = "a5847fa4a5f878be214e0c2431b5abefc312a7139d0ee4d135933be58f858fe3"
MALFORMED = (
    ValueError,
    TypeError,
    OverflowError,
    RecursionError,
    csv.Error,
    ET.ParseError,
)


def load_answers(data_dir=None) -> dict[str, dict]:
    """Analysis only. Verify the original bytes and every derived group key."""
    source = Path(data_dir) if data_dir is not None else DATA
    cases = load_cases(source)
    labels = read_pinned(source / "answers.jsonl", ANSWER_SHA256)
    if any(labels[uid]["group"] != group(row) for uid, row in cases.items()):
        raise ValueError("Case and answer groups disagree")
    return {uid: labels[uid] for uid in cases}


def _require(condition):
    if not condition:
        raise ValueError("Unsupported output")


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs))
    return obj


def _finite(text):
    number = float(text)
    _require(math.isfinite(number))
    return number


_DECODER = json.JSONDecoder(
    object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite
)


def _equal(a, b):
    """Typed equality at every depth. In particular, True, 1 and 1.0 differ."""
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(v, b[k]) for k, v in a.items())
    return a == b


_TYPES = {
    "string": (str,),
    "object": (dict,),
    "array": (list,),
    "boolean": (bool,),
    "integer": (int,),
    "number": (int, float),
    "null": (type(None),),
}


def _schema_ok(value, spec):
    """Project subset of the declared schema, including a closed set of fields."""
    kind = spec.get("type")
    if kind not in (None, "any") and type(value) not in _TYPES.get(kind, ()):
        return False
    if "enum" in spec and not any(_equal(value, x) for x in spec["enum"]):
        return False
    if isinstance(value, dict):
        props = spec.get("properties", {})
        return set(spec.get("required", [])) <= value.keys() <= props.keys() and all(
            _schema_ok(v, props[k]) for k, v in value.items()
        )
    if isinstance(value, list):
        return all(_schema_ok(v, spec.get("items", {})) for v in value)
    return True


def _function(row, target, text):
    call = _DECODER.decode(text)
    _require(type(call) is dict and set(call) == {"name", "arguments"})
    _require(type(call["name"]) is str and call["name"].strip())
    _require(type(call["arguments"]) is dict)
    (function,) = row["catalog"]
    name = call["name"] == function["name"]
    args, gold, params = call["arguments"], target["gold"], function["parameters"]
    ok = (
        name
        and set(params.get("required", ())) <= args.keys() <= gold.keys()
        and all(any(_equal(v, x) for x in gold[k]) for k, v in args.items())
        and all(k in args or "" in allowed for k, allowed in gold.items())
    )
    valid = name and _schema_ok(args, params)
    return dict(
        ok=ok,
        valid=valid,
        strict=ok and valid,
        semantic=ok,
        action=digest([call]),
    )


def _edge(a, b, weight):
    _require(re.fullmatch("[A-Z]", a) and re.fullmatch("[A-Z]", b))
    _require(re.fullmatch(r"[1-9]\d*", str(weight)))
    return a, b, int(weight)


def _graph_edges(fmt, text):
    out = []
    if fmt == "json":
        obj = _DECODER.decode(text)
        _require(type(obj) is dict and set(obj) == {"directed", "edges"})
        _require(obj["directed"] is True and type(obj["edges"]) is list)
        for item in obj["edges"]:
            _require(type(item) is dict and set(item) == {"source", "target", "weight"})
            _require(type(item["weight"]) is int)
            out.append(_edge(item["source"], item["target"], item["weight"]))
    elif fmt == "csv":
        rows = list(csv.reader(io.StringIO(text), strict=True))
        _require(rows and rows[0] == ["source", "target", "weight"])
        out.extend(_edge(*r) for r in rows[1:])
    elif fmt == "xml":
        _require("<!" not in text and "<?" not in text)
        _require(not re.search(r"\sxmlns(?:\:|\s*=)", text))
        root = ET.fromstring(text)
        _require(root.tag == "graph" and root.attrib == {"directed": "true"})
        _require(not (root.text or "").strip())
        for e in root:
            _require(e.tag == "edge" and len(e) == 0)
            _require(not (e.text or "").strip() and not (e.tail or "").strip())
            _require(set(e.attrib) == {"source", "target", "weight"})
            out.append(_edge(e.get("source"), e.get("target"), e.get("weight")))
    elif fmt == "dot":
        m = re.fullmatch(r"digraph\s+G\s*\{(.*)\}", text, re.S)
        _require(m)
        pattern = re.compile(
            r"\s*([A-Z])\s*->\s*([A-Z])\s*\[\s*weight\s*=\s*(\d+)\s*\]\s*;?\s*"
        )
        body, start = m[1], 0
        while start < len(body):
            edge = pattern.match(body, start)
            _require(edge)
            out.append(_edge(*edge.groups()))
            start = edge.end()
    else:
        _require(fmt == "text")
        for line in text.splitlines():
            match = re.fullmatch(r"([A-Z]) to ([A-Z]) costs (\d+)\.?", line.strip())
            _require(match)
            out.append(_edge(*match.groups()))
    _require(out and len({(a, b) for a, b, _ in out}) == len(out))
    return out


def _graph(row, target, text):
    fmt = row["format"]
    gold = [tuple(t) for t in target["edges"]]
    try:
        actual = _graph_edges(fmt, text)
    except MALFORMED:
        # Require every
        # fragment to parse, with no extraneous content or unconsumed suffix.
        if fmt == "xml":
            parts = [_graph_edges(fmt, t.strip()) for t in text.splitlines()]
            _require(len(parts) > 1 and all(len(p) == 1 for p in parts))
            actual = [p[0] for p in parts]
        elif fmt == "text":
            actual = _graph_edges(fmt, re.sub(r"(?<=\.)\s+", "\n", text))
        else:
            raise
        return {"semantic": sorted(actual) == sorted(gold)}
    ok, ordered = sorted(actual) == sorted(gold), actual == gold
    return dict(
        valid=True,
        ok=ok,
        semantic=ok,
        ordered=ordered,
        strict=ordered,
        action=digest(sorted(actual)),
    )


_FLAGS = re.I | re.ASCII
_SELECT = re.compile(
    r"SELECT\s+([a-z_]+(?:\s*,\s*[a-z_]+)*)\s+FROM\s+shipments\s+"
    r"WHERE\s+city\s*=\s*'([A-Za-z]+)'\s+AND\s+weight\s*>=\s*([0-9]+)\s*;",
    _FLAGS,
)
_COLUMNS = {"shipment_id", "city", "weight", "priority"}
_FILTER = re.compile(r"(?:city\s*=\s*'([a-z]+)'|'([a-z]+)'\s*=\s*city)", _FLAGS)
_TERM = re.compile(
    r"(city|shipment_id|weight|priority|'[a-z]+')(?:\s+AS\s+([a-z_]+))?", _FLAGS
)


def _sql_values(text, expected):
    """Sufficient match of row values, assuming exact case-sensitive equality.

    Ignore alias metadata. Allow the filtered city as a literal in the city
    column only, and reverse either the two conditions or the equality operands.
    No general claim of SQL equivalence, collation or executable validity.
    """
    match = re.fullmatch(
        r"SELECT\s+([^;]+?)\s+FROM\s+shipments\s+WHERE\s+([^;]+);", text, _FLAGS
    )
    if not match:
        return False
    terms = [s.strip() for s in match[1].split(",")]
    conditions = re.split(r"\s+AND\s+", match[2].strip(), flags=_FLAGS)
    if len(terms) != len(expected["columns"]) or len(conditions) != 2:
        return False
    if not _FILTER.fullmatch(conditions[0]):
        conditions.reverse()
    city = _FILTER.fullmatch(conditions[0])
    weight = re.fullmatch(r"weight\s*>=\s*([0-9]+)", conditions[1], _FLAGS)
    if not city or not weight or (city[1] or city[2]) != expected["city"]:
        return False
    if int(weight[1]) != expected["threshold"]:
        return False
    for term, column in zip(terms, expected["columns"]):
        m = _TERM.fullmatch(term)
        if not m:
            return False
        if m[1].startswith("'"):
            if column != "city" or m[1][1:-1] != expected["city"]:
                return False
        elif m[1].lower() != column:
            return False
    return True


def _sql(target, text):
    expected = target["expected"]
    m = _SELECT.fullmatch(text)
    if not m:
        return {"semantic": _sql_values(text, expected)}
    columns = [c.strip().lower() for c in m[1].split(",")]
    _require(set(columns) <= _COLUMNS)
    query = dict(columns=columns, city=m[2], threshold=int(m[3]))
    ok = query == expected
    return dict(valid=True, ok=ok, semantic=ok, strict=ok, action=digest(query))


def score(row: dict, target: dict, text: str, done: bool) -> dict:
    """Grade decoded text with the final stop token removed by the caller.

    done: the decoder actually emitted a stop token. An unfinished answer cannot
    earn any credit. valid: meets the schema (BFCL) or format parser (graph/SQL).
    ok: BFCL typed reference match, directed weighted graph ignoring order, or
    restricted SQL with correct projection and predicates. strict: ok plus BFCL
    schema validity or requested graph edge order; identical to ok for SQL.
    ordered: graph with correct ordered edges only. semantic: ok or a sufficient
    static diagnostic for XML/text fragments or SELECT values. action: SHA-256 of
    the parsed object (for graphs, sorted edges), empty if unavailable. It does
    not imply a correct answer. Exact raw ID and text matches are separate checks.
    """
    result = dict(
        done=bool(done),
        ok=False,
        valid=False,
        strict=False,
        ordered=False,
        semantic=False,
        action="",
    )
    if not done:
        return result
    text = text.strip()
    try:
        if row["kind"] == "single":
            parsed = _function(row, target, text)
        elif row["kind"] == "graph":
            parsed = _graph(row, target, text)
        elif row["kind"] == "sql":
            parsed = _sql(target, text)
        else:
            raise RuntimeError("Unexpected task type")
    except MALFORMED:
        return result
    result.update(parsed)
    return result
