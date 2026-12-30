"""Public inputs for the cross-family trial. No labels, model calls or file writes."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
REQUEST_SHA256 = "63583d99693f5827c8a046fbef16034bba4b6973ae81f2ddd47e3410266d1580"
TEMPLATE_DATE = "29 Dec 2026"
CALL = (
    "Use the selected function exactly once. Return one JSON object on a single "
    'line in the format {"name": "function_name", "arguments": {"key": "value"}}. '
    "Use the actual function name and argument values. Put one space after "
    "each colon and comma. Do not add commentary, tags or Markdown fences."
)
# Both SQL conditions deliberately share the same proposal, independent of
# the query. The text condition always guesses A as the first node.
_SQL = "SELECT shipment_id, city, weight FROM shipments WHERE city = '"
_HINTS = {
    "graph_dot": "digraph G {\n",
    "graph_csv": "source,target,weight\n",
    "graph_xml": '<graph directed="true"><edge source="',
    "graph_json": '{"directed": true, "edges": [{"source": "',
    "graph_text": "A to ",
    "sql_fixed": _SQL,
    "sql_variable": _SQL,
}
COUNTS = {"bfcl": 658, **dict.fromkeys(_HINTS, 48)}


def digest(value) -> str:
    raw = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    return sha256(raw.encode("utf-8")).hexdigest()


def read_pinned(path: Path, expected: str) -> dict[str, dict]:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    rows = [json.loads(line) for line in raw.splitlines()]
    result = {x["id"]: x for x in rows}
    if len(rows) != len(result):
        raise ValueError(f"Duplicate ID in {path.name}")
    return result


def load_cases(data_dir=None) -> dict[str, dict]:
    """Keep the original public input order. No targets or answer-derived fields."""
    source = Path(data_dir) if data_dir is not None else DATA
    rows = read_pinned(source / "requests.jsonl", REQUEST_SHA256)
    result = {uid: row for uid, row in rows.items() if row["suite"] in COUNTS}
    if Counter(x["suite"] for x in result.values()) != COUNTS:
        raise ValueError("Unexpected suite counts")
    return result


def group(row: dict) -> str:
    """Original schema, graph or SQL group, before merging duplicate questions."""
    if row["suite"] == "bfcl":
        return digest(row["catalog"][0])
    if row["kind"] not in ("graph", "sql"):
        raise ValueError("Unknown case type")
    return row["kind"] + "-" + row["id"].rsplit("-", 1)[1]


def limit(row: dict) -> int:
    return {"single": 96, "graph": 256, "sql": 96}[row["kind"]]


def messages(row: dict) -> list[dict[str, str]]:
    """A single user turn, independent of native tool support and system roles."""
    source = row["messages"]
    if [m["role"] for m in source] not in (["user"], ["system", "user"]):
        raise ValueError("Unexpected source message roles")
    if row["suite"] == "bfcl":
        (function,) = row["catalog"]
        chunks = [
            CALL,
            "Selected function:\n" + json.dumps(function, ensure_ascii=False),
        ]
    else:
        chunks = [row["instruction"]]
    if len(source) == 2:
        chunks.append("Additional context:\n" + source[0]["content"])
    chunks.append("Request:\n" + source[-1]["content"])
    return [{"role": "user", "content": "\n\n".join(chunks)}]


def prompt_ids(tok, row: dict) -> list[int]:
    template = tok.apply_chat_template(
        messages(row),
        add_generation_prompt=True,
        enable_thinking=False,
        date_string=TEMPLATE_DATE,
        tokenize=False,
    )
    return list(tok.encode(template, add_special_tokens=False))


def _call_hints(row: dict) -> tuple[str, str]:
    (function,) = row["catalog"]
    params = function["parameters"]
    props = params["properties"]
    name = json.dumps(function["name"], ensure_ascii=False)
    start = '{"name": ' + name + ', "arguments": {'
    if not props:
        return start + "}}", start + "}}"
    required = set(params.get("required", ()))
    first = next((k for k in props if k in required), next(iter(props)))
    value = {"string": ' "', "array": " [", "object": " {"}.get(
        props[first].get("type"), ""
    )
    return start + '"', start + json.dumps(first, ensure_ascii=False) + ":" + value


def hint_text(row: dict, method: str) -> str:
    """Proposal before token alignment and token-level corruption for wrong."""
    if method in ("ar", "dflash"):
        return ""
    if row["suite"] == "bfcl" and method in ("header", "schema"):
        return _call_hints(row)[method == "schema"]
    if row["suite"] in _HINTS and method in ("schema", "wrong"):
        return _HINTS[row["suite"]]
    raise ValueError(f"Unsupported method {method} for {row['suite']}")


def hint_ids(tok, row: dict, method: str, width: int) -> list[int]:
    """First block, including the anchor. H and S share both encoding operations.

    A tokenizer may merge the opening quote with the first key. To prevent a
    partial token from introducing a new mismatch, end H at the longest whole
    token prefix shared with S. The logged IDs are authoritative for the trial.
    """
    if type(width) is not int or width < 2:
        raise ValueError("Need room for the anchor and at least one proposal")
    if method in ("ar", "dflash"):
        return []
    if row["suite"] == "bfcl" and method in ("header", "schema"):
        h, s = (
            list(tok.encode(text, add_special_tokens=False))[:width]
            for text in _call_hints(row)
        )
        end = next(
            (i for i, (x, y) in enumerate(zip(h, s)) if x != y), min(len(h), len(s))
        )
        if end < 2:
            raise ValueError("No shared header after anchor")
        return s[:end] if method == "header" else s
    hint = list(tok.encode(hint_text(row, method), add_special_tokens=False))[:width]
    if len(hint) < 2:
        raise ValueError(f"Proposal too short for {row['suite']}")
    if method == "wrong":
        # The caller sets the actual anchor after prefill. Keep every other
        # position except the first proposed ID unchanged, including the width.
        hint[1] = min(tok.eos_token_ids)
    return hint
