"""Describe paired latencies after the forecast is fixed. CPU only."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
from math import fsum, isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("q35_4", "q35_9", "q35_27", "g4_12", "g4_31", "llama_8", "q3_4", "q3_8")
COUNTS = {
    "bfcl": 658,
    "graph_csv": 48,
    "graph_json": 48,
    "graph_dot": 48,
    "graph_xml": 48,
    "graph_text": 48,
    "sql_fixed": 48,
    "sql_variable": 48,
}
METHOD = {"ar": "A", "dflash": "D", "schema": "S", "header": "H", "wrong": "R"}
TRACE = (
    "ids_sha",
    "offered",
    "accepted",
    "first_emitted",
    "rounds",
    "drafts",
    "total_accepted",
    "target_nodes",
)
MS = 1_000_000


def require(ok, *details):
    if not ok:
        raise ValueError(" ".join(map(str, details)))


def equal(left, right):
    require(isclose(left, right, abs_tol=1e-7, rel_tol=1e-12), "identity", left, right)


def validate(r):
    method, first, n = r["method"], r["first"], r["rounds"]
    limit = 256 if r["suite"].startswith("graph_") else 96
    width = 10 if r["model"] == "llama_8" else 16
    require(r["block"] == width and 1 <= n <= r["length"] <= limit, "length")
    require(r["done"] or r["length"] == limit, "missing EOS")
    require(
        0
        < r["prepare_ns"]
        <= r["ready_ns"]
        < r["prefill_ns"]
        <= r["first_ns"]
        <= r["last_ns"]
        <= r["ns"],
        "time order",
    )
    hint = method in ("schema", "header", "wrong")
    require(2 <= r["prefix_len"] <= width if hint else r["prefix_len"] == 0, "width")
    used = hint and (r["agree"] or method == "wrong") and n > 1
    expected = "stop" if n == 1 else method if used or method == "ar" else "dflash"
    require(first == expected, "first source", first, expected)
    offered = {"ar": 0, "stop": 0, "dflash": width - 1}.get(first, r["prefix_len"] - 1)
    hits = r["accepted"]
    require(r["offered"] == offered and 0 <= hits <= offered, "first acceptance")
    if n == 1:
        require(
            r["length"] == 1
            and r["first_emitted"] == 0
            and r["prefill_ns"] == r["last_ns"],
            "terminal prefill",
        )
    else:
        require(
            r["prefill_ns"] < r["first_ns"]
            and 1 <= r["first_emitted"] <= r["length"] - 1,
            "first verification",
        )
        require(
            r["first_emitted"] == hits + 1
            or (r["first_emitted"] == hits and r["done"] and n == 2),
            "bonus",
        )
    if first == "wrong" and hits:
        require(hits == 1 and n == r["length"] == 2 and r["done"], "accepted EOS")
    if method == "ar":
        require(
            n == r["length"] and r["target_nodes"] == n - 1 and not r["total_accepted"],
            "AR trajectory",
        )
    require(r["drafts"] == (0 if method == "ar" else n - 1 - used), "draft count")
    require(
        hits <= r["total_accepted"] and r["total_accepted"] + n - r["length"] in (0, 1),
        "total acceptance",
    )


def check_question(q, control):
    """Two complete reversed repeats. Keep every timing and outcome."""
    expected = {"A", "D", "S", control}
    require(all(set(t) == expected for t in q), "missing method or repeat")
    for key in ("number", "block", "prompt_len", "same_hint"):
        require(len({r[key] for t in q for r in t.values()}) == 1, key)
    for name in expected:
        a, b = (t[name] for t in q)
        require(
            a["slot"] + b["slot"] == 3 and a["prefix_len"] == b["prefix_len"], "inverse"
        )
    seen = {}
    for t in q:
        require({r["slot"] for r in t.values()} == set(range(4)), "slots")
        s, c = t["S"], t[control]
        if control == "H":
            require(
                c["prefix_len"] <= s["prefix_len"]
                and (c["prefix_len"] == s["prefix_len"]) == s["same_hint"],
                "header",
            )
        else:
            require(c["prefix_len"] == s["prefix_len"], "wrong width")
        for r in t.values():
            output = tuple(
                r[k]
                for k in ("length", "done", "text_sha", "strict", "action", "agree")
            )
            require(seen.setdefault(r["ids_sha"], output) == output, "ID inconsistency")


def path(s):
    if s["first"] == "stop":
        return "no_check"
    if s["first"] == "dflash":
        return "fallback"
    if not s["accepted"]:
        return "reject"
    return "full" if s["accepted"] == s["offered"] else "partial"


def control_path(t):
    s = t["S"]
    if "R" in t:
        r = t["R"]
        if r["first"] == "stop":
            return "no_check"
        return "accepted_eos" if r["accepted"] else "rejected_eos"
    h = t["H"]
    if s["same_hint"]:
        return "same_hint"
    if s["first"] != "schema" or h["first"] != "header":
        return "not_both_used"
    if s["accepted"] < h["offered"]:
        return "inside_header"
    return "past_header" if s["accepted"] > h["offered"] else "end_header"


def delta(t, left, right):
    x, y = t[left], t[right]
    gain = y["accepted"] - x["accepted"]
    if "stop" in (x["first"], y["first"]):
        label = "no_check"
    elif any(r["method"] != r["first"] for r in (x, y)):
        label = "fallback"
    else:
        label = "more" if gain > 0 else "less" if gain < 0 else "same"
    nx, ny = x["rounds"], y["rounds"]
    tx, ty = x["ns"] / MS, y["ns"] / MS
    cx, cy = tx / nx, ty / ny
    saved = (x["ns"] - y["ns"]) / MS
    count = (nx - ny) * (cx + cy) / 2
    price = (cx - cy) * (nx + ny) / 2
    equal(saved, count + price)
    # Decompose total time separately at observed boundaries.
    stamps = ("ready_ns", "prefill_ns", "first_ns", "ns")
    a, b, c, d = (x[k] - y[k] for k in stamps)
    times = (a / MS, (b - a) / MS, (c - b) / MS, (d - c) / MS)
    equal(saved, fsum(times))
    return dict(
        acceptance=label,
        positions=str(gain),
        rounds="fewer" if nx > ny else "more" if nx < ny else "same",
        schema=path(t["S"]),
        control=control_path(t),
        means=dict(
            x_ms=tx,
            y_ms=ty,
            saving_ms=saved,
            x_rounds=nx,
            y_rounds=ny,
            rounds_saved=nx - ny,
            x_price_ms=cx,
            y_price_ms=cy,
            count_ms=count,
            price_ms=price,
            ready_ms=times[0],
            prefill_ms=times[1],
            first_ms=times[2],
            rest_ms=times[3],
            x_accepted=x["accepted"],
            y_accepted=y["accepted"],
            gain=gain,
        ),
        counts=dict(
            same_ids_pairs=x["ids_sha"] == y["ids_sha"],
            strict_loss_pairs=x["strict"] and not y["strict"],
            faster_pairs=saved > 0,
            slower_pairs=saved < 0,
            longer_pairs=label == "more",
            longer_slower_pairs=label == "more" and saved < 0,
            longer_fewer_pairs=label == "more" and nx > ny,
            longer_fewer_slower_pairs=label == "more" and nx > ny and saved < 0,
            extra_positions=gain if label == "more" else 0,
            extra_on_fewer=gain if label == "more" and nx > ny else 0,
        ),
    )


def summarize(questions, denominator):
    rows = [r for q in questions for r in q]
    result = dict(questions=len(questions), pairs=len(rows), contribution_ms=0)
    if not rows:
        return result
    for key in rows[0]["means"]:
        result[key] = fsum(r["means"][key] for r in rows) / len(rows)
    for key in rows[0]["counts"]:
        result[key] = sum(r["counts"][key] for r in rows)
    result["slower_questions"] = sum(
        fsum(r["means"]["saving_ms"] for r in q) < 0 for q in questions
    )
    result["contribution_ms"] = result["saving_ms"] * len(questions) / denominator
    equal(result["saving_ms"], result["count_ms"] + result["price_ms"])
    return result


def category(q, key):
    return q[0][key] if q[0][key] == q[1][key] else "mixed"


def partition(questions, key, denominator, contribution):
    groups = defaultdict(list)
    for q in questions:
        groups[category(q, key)].append(q)
    output = {k: summarize(groups[k], denominator) for k in sorted(groups)}
    equal(fsum(g["contribution_ms"] for g in output.values()), contribution)
    return output


def table(questions):
    n = len(questions)
    total = summarize(questions, n)
    out = {"total": total}
    for key in ("acceptance", "rounds", "schema", "control"):
        out["by_" + key] = partition(questions, key, n, total["contribution_ms"])
    longer = [q for q in questions if category(q, "acceptance") == "more"]
    share = out["by_acceptance"].get("more", {}).get("contribution_ms", 0)
    out["longer_by_rounds"] = partition(longer, "rounds", n, share)
    out["longer_by_positions"] = partition(longer, "positions", n, share)
    return out


def identical(q, arms):
    return len({t[m]["ids_sha"] for t in q for m in arms}) == 1


def diagnostic(questions, left, right, *, same_hint=False):
    """Check hashes and counts in two expected negative controls."""
    pairs = [
        (t[left], t[right])
        for q in questions
        for t in q
        if (t["S"]["same_hint"] if same_hint else t[right]["first"] == "dflash")
    ]
    return dict(
        pairs=len(pairs),
        differences={key: sum(x[key] != y[key] for x, y in pairs) for key in TRACE},
    )


def cell(index, control):
    questions = [index[i] for i in sorted(index)]
    for q in questions:
        check_question(q, control)
    cohorts = {
        "common_ids": [identical(q, ("D", "S", control)) for q in questions],
        "applicable": [
            all(
                t[m]["agree"] and t[m]["first"] == t[m]["method"]
                for t in q
                for m in ("D", "S", control)
            )
            for q in questions
        ],
    }
    out = {"fallback": diagnostic(questions, "D", "S")}
    if control == "H":
        out["same_hint"] = diagnostic(questions, "H", "S", same_hint=True)
        out["header_fallback"] = diagnostic(questions, "D", "H")
    else:
        # Actual rejection excludes EOS acceptance and changes of anchor.
        cohorts["rejected"] = [
            ok and all(t["R"]["accepted"] == 0 for t in q)
            for ok, q in zip(cohorts["applicable"], questions, strict=True)
        ]
        cohorts["rejected_ids"] = [
            ok and same
            for ok, same in zip(cohorts["rejected"], cohorts["common_ids"], strict=True)
        ]
        cohorts["both_rejected"] = [
            ok and all(t["S"]["accepted"] == 0 for t in q)
            for ok, q in zip(cohorts["rejected"], questions, strict=True)
        ]
    for left, right in (("D", "S"), ("D", control), (control, "S")):
        stats = [[delta(t, left, right) for t in q] for q in questions]
        exact = [identical(q, (left, right)) for q in questions]
        matched = [v for v, yes in zip(stats, exact, strict=True) if yes]
        changed = [v for v, yes in zip(stats, exact, strict=True) if not yes]
        result = dict(all=table(stats), same_ids=table(matched))
        result["other_ids"] = summarize(changed, len(stats))
        result["same_ids_contribution_ms"] = summarize(matched, len(stats))[
            "contribution_ms"
        ]
        equal(
            result["all"]["total"]["saving_ms"],
            result["same_ids_contribution_ms"] + result["other_ids"]["contribution_ms"],
        )
        for name, mask in cohorts.items():
            subset = [v for v, yes in zip(stats, mask, strict=True) if yes]
            result[name] = summarize(subset, len(stats))
        out[left + "-" + right] = result
    for name in ("all", *cohorts):
        totals = [out[k][name] for k in ("D-S", "D-" + control, control + "-S")]
        a, b, c = [x["total"] for x in totals] if name == "all" else totals
        if a["questions"]:
            for k in (
                "saving_ms",
                "rounds_saved",
                "gain",
                "ready_ms",
                "prefill_ms",
                "first_ms",
                "rest_ms",
            ):
                equal(a[k], b[k] + c[k])
    return out


def analyze(rows, models=MODELS, counts=COUNTS):
    index = defaultdict(lambda: defaultdict(lambda: [{}, {}]))
    n = 0
    for r in rows:
        model, suite, rep = r["model"], r["suite"], r["rep"]
        require(
            model in models and suite in counts and rep in (0, 1),
            "unexpected assignment",
        )
        require(r["method"] in METHOD, "unknown method")
        m = METHOD[r["method"]]
        t = index[model, suite][r["id"]][rep]
        require(m not in t, "duplicate")
        validate(r)
        t[m] = r
        n += 1
    result = {}
    for model in models:
        result[model] = {}
        for suite, expected in counts.items():
            group = index[model, suite]
            require(
                len(group) == expected
                and group.keys() == index[models[0], suite].keys(),
                "missing question",
                model,
                suite,
            )
            result[model][suite] = cell(group, "H" if suite == "bfcl" else "R")
    return dict(rows=n, models=result)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, default=ROOT / "derived/rows.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "derived/mechanism.json")
    args = p.parse_args()
    digest = hashlib.sha256()

    def read():
        with args.rows.open("rb") as src:
            for line in src:
                digest.update(line)
                yield json.loads(line)

    result = analyze(read())
    result["rows_sha256"] = digest.hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(
            result, out, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        out.write("\n")
    print(result["rows"], result["rows_sha256"])


if __name__ == "__main__":
    main()
