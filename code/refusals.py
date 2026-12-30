"""Retrospective paired contrasts for rejected graph and SQL proposals. CPU only."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from assets import ROOT, MODELS, SUITES, check, read, rows, sha, write
from cases import digest
from effects import DRAWS, SEEDS, ci, draw_weights, grouped
from extract import summary
from predict import domain, layout
from refusal_source import provenance
from verify import check_block, committed, folder, inputs, load_block

PROTOCOL = ROOT / "protocol/refusals.md"
FORMATS = tuple(s for s in SUITES if s != "bfcl")
CONTRASTS = {"D-R": ("dflash", "wrong"), "R-S": ("wrong", "schema")}
FIELDS = ("before_ms", "check_ms", "after_ms", "saved_ms", "rounds")
MISMATCHES = ("anchor", "width", "correction", "emitted", "ids", "done", "tail")


@dataclass(frozen=True, slots=True)
class Pair:
    delta: tuple[int, ...]
    # None means at least one method did not reject. An empty set means a match.
    differences: frozenset[str] | None


def segments(event):
    log = event["log"]
    anchor = log[0][-1]
    first = log[1][-1] if len(log) > 1 else anchor
    total = event["ns"]
    check(0 < anchor <= first <= total, "time bounds")
    return anchor, first - anchor, total - first, total, len(log)


def rejected(event):
    log = event["log"]
    return (
        len(log) > 1
        and log[1][0] == event["method"]
        and len(log[1][1]) > 0
        and log[1][3] == 0
    )


def compare(left, right):
    delta = tuple(x - y for x, y in zip(segments(left), segments(right), strict=True))
    check(sum(delta[:3]) == delta[3], "time partition")
    if not (rejected(left) and rejected(right)):
        return Pair(delta, None)
    a, b = left["log"], right["log"]
    # The discarded part of the first check is intentionally not compared.
    mismatches = dict(
        anchor=left["ids"][0] != right["ids"][0],
        width=a[1][5] != b[1][5],
        correction=a[1][2][0] != b[1][2][0],
        emitted=a[1][4] != b[1][4],
        ids=left["ids"] != right["ids"],
        done=left["done"] != right["done"],
        tail=[s[:-1] for s in a[2:]] != [s[:-1] for s in b[2:]],
    )
    return Pair(delta, frozenset(k for k, v in mismatches.items() if v))


def subset(pairs, weights, include):
    """Count eligible repetitions first. Estimate only on complete questions."""
    values, indices = [], []
    counts = dict(pairs=0, questions=0, faster_pairs=0, faster_both=0, draws=0)
    for index, question in enumerate(pairs):
        eligible = [p.delta for p in question if include(p)]
        faster = sum(v[3] > 0 for v in eligible)
        counts["pairs"] += len(eligible)
        counts["faster_pairs"] += faster
        if len(eligible) == 2:
            counts["questions"] += 1
            counts["faster_both"] += int(faster == 2)
            indices.extend((index, index))
            values.extend(eligible)
    if not values:
        return counts | dict.fromkeys(FIELDS)
    sums = [sum(column) for column in zip(*values, strict=True)]
    check(sum(sums[:3]) == sums[3], "total time partition")
    point, samples = grouped(
        np.asarray(values, dtype=np.float64), np.asarray(indices), weights
    )
    counts["draws"] = len(samples)
    for i, name in enumerate(FIELDS):
        scale = 1 if name == "rounds" else 1_000_000
        estimate = float(point[i] / scale)
        counts[name] = (
            ci(estimate, samples[:, i] / scale)
            if counts["questions"] > 1
            else dict(estimate=estimate, low=None, high=None)
        )
    return counts


def contrast(pairs, weights):
    check(
        len(pairs) == weights.shape[1] and all(len(p) == 2 for p in pairs),
        "incomplete pairs",
    )
    rejected_pairs = [
        p.differences for q in pairs for p in q if p.differences is not None
    ]
    return dict(
        all=subset(pairs, weights, lambda p: True),
        rejected=subset(pairs, weights, lambda p: p.differences is not None),
        matched=subset(pairs, weights, lambda p: p.differences == frozenset()),
        mismatches={k: sum(k in d for d in rejected_pairs) for k in MISMATCHES},
    )


def registry(path, cases):
    table = {}
    n = 0
    for row in rows(path):
        n += 1
        uid = row["id"]
        check(uid in cases and row["suite"] == cases[uid].suite, "row suite")
        if row["suite"] not in FORMATS:
            continue
        key = row["model"], uid, row["rep"], row["method"]
        check(key not in table, "duplicate assignment")
        table[key] = row
    check(n == 63616 and len(table) == 21504, "incomplete registry")
    return table


def check_row(event, feature, row, synthetic):
    check(
        event.get("synthetic", False) is synthetic
        and type(event["done"]) is bool
        and all(
            type(event[k]) is int
            for k in (
                "rep",
                "slot",
                "number",
                "ns",
                "prepare_ns",
                "ready_ns",
                "block",
                "prefix_len",
                "prompt_len",
            )
        )
        and all(type(v) is int for step in event["log"] for v in step[3:])
        and all(type(v) is int for v in event["ids"]),
        "event origin or types",
    )
    expected = summary(event, feature) | {"done": event["done"]}
    check(
        all(type(row[k]) is type(v) and row[k] == v for k, v in expected.items()),
        "assignment or counters",
    )


def read_block(raw, plan, record, meta, machine, synthetic):
    """Verify the unique accepted attempt and its entire chain of file digests."""
    base = folder(raw, plan)
    check(
        not any(p.is_symlink() for p in (base.parent, base))
        and not any(d.is_symlink() for d in base.glob("try-*")),
        "linked block",
    )
    for marker in base.glob("try-*/accepted.json"):
        check(
            all(
                not (marker.parent / k).is_symlink()
                for k in ("accepted.json", "begin.json", "end.json", "events.jsonl.gz")
            ),
            "linked file",
        )
    attempt = committed(base, plan, meta["pin"])
    check(
        attempt is not None
        and attempt.name == record["attempt"]
        and sha(attempt / "accepted.json") == record["sha256"],
        "accepted attempt",
    )
    begin, end = read(attempt / "begin.json"), read(attempt / "end.json")
    start = datetime.fromisoformat(begin["before"]["utc"])
    finish = datetime.fromisoformat(end["after"]["utc"])
    cut = datetime.fromisoformat(meta["forecast"])
    check(
        begin["machine"] == machine
        and begin["pin"] == meta["pin"]
        and begin["guard"] == (meta["guard"] if plan["phase"] else None)
        and begin["block"] == digest(plan)
        and all(begin[k] == plan[k] for k in ("model", "number", "phase"))
        and begin.get("synthetic", False) is end.get("synthetic", False) is synthetic
        and start.isoformat() == record["start"]
        and finish.isoformat() == record["end"]
        and start <= finish
        and (cut < start if plan["phase"] else finish < cut),
        "attempt provenance",
    )
    events = load_block(attempt / "events.jsonl.gz")
    check(
        len(events) == record["events"] == end["events"] == 96
        and record["duration_s"] == end["wall"]
        and sum(e["ns"] for e in events) <= end["wall"] * 1e9,
        "attempt count or time",
    )
    return events


def collect(raw, blocks, table, cases, meta, hardware, synthetic):
    cells = defaultdict(dict)
    checked = 0
    missing = object()
    for model in MODELS:
        _, features, plans, config = inputs(model)
        device = hardware["models"][model]
        check(
            device["width"] == config["block"] and device["eos"] == config["eos"],
            "model metadata",
        )
        for plan in plans:
            record = next(blocks, missing)
            check(
                isinstance(record, dict)
                and all(type(record[k]) is int for k in ("number", "phase", "events"))
                and all(
                    plan[k] == record[k] for k in ("model", "suite", "number", "phase")
                )
                and record["events"] == len(plan["first"]) * 2,
                "block manifest",
            )
            suite = plan["suite"]
            if suite not in FORMATS:
                continue
            events = read_block(
                raw, plan, record, meta, hardware["environment"], synthetic
            )
            check_block(events, plan, features, config)
            checked += 1
            by_pair = defaultdict(dict)
            for e in events:
                uid, rep, method = e["id"], e["rep"], e["method"]
                row = table.pop((model, uid, rep, method), None)
                check(row is not None, "missing assignment")
                check_row(e, features[uid], row, synthetic)
                by_pair[uid, rep][method] = e
            for (uid, rep), entry in by_pair.items():
                cell = cells[model, suite]
                key = cases[uid].group, rep
                check(key not in cell, "duplicate group")
                cell[key] = {
                    k: compare(entry[x], entry[y]) for k, (x, y) in CONTRASTS.items()
                }
    check(
        checked == 224 and next(blocks, missing) is missing and not table,
        "incomplete study",
    )
    return cells


def estimates(cells, cases):
    designs = {}
    for name in ("graph", "sql"):
        labels = sorted(
            {case.group for case in cases.values() if domain(case.suite) == name}
        )
        check(len(labels) == 48, "group count")
        designs[name] = (labels, draw_weights(labels, SEEDS[name], DRAWS))
    models = {}
    for model in MODELS:
        models[model] = {}
        for suite in FORMATS:
            cell = cells[model, suite]
            labels, weights = designs[domain(suite)]
            check(len(cell) == 96, "missing repetitions")
            models[model][suite] = {
                key: contrast(
                    [[cell[g, r][key] for r in (0, 1)] for g in labels], weights
                )
                for key in CONTRASTS
            }
    return models


def study(source, raw):
    files = {
        "source": source / "rows.jsonl",
        "blocks_sha256": source / "full-blocks.jsonl",
        "protocol": PROTOCOL,
        "traces_sha256": source / "traces.json",
        "hardware_sha256": source / "hardware.json",
    }
    hashes = {k: sha(p) for k, p in files.items()}
    traces, hw = read(files["traces_sha256"]), read(files["hardware_sha256"])
    synthetic = provenance(source, raw, traces, hw, hashes)
    cases = layout()
    table = registry(files["source"], cases)
    cells = collect(
        raw, rows(files["blocks_sha256"]), table, cases, traces["meta"], hw, synthetic
    )
    models = estimates(cells, cases)
    check(all(sha(p) == hashes[k] for k, p in files.items()), "changed input")
    return dict(**hashes, synthetic=synthetic, models=models)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Output path already exists")
    result = study(args.input, args.raw)
    write(args.out, result)
    print(
        "Synthetic" if result["synthetic"] else "Study",
        "224 blocks, 56 cells, SHA-256",
        sha(args.out),
    )
