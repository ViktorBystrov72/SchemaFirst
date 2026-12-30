"""CPU audit of trajectory equivalence, timing controls, and the measured host."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np

from assets import ROOT, MODELS, SUITES, check, read, rows, sha, write
from cases import digest
from effects import SEEDS, DRAWS, comparisons, grouped, ci, draw_weights
from ledger import PIN, verify
from plan import methods
from predict import layout, domain
from run import check_seal
from secondary import validate
from verify import check_block, committed, folder, inputs, load_block

PREFIX = "Note: No thermal warning level has been recorded"
NOMINAL = (
    PREFIX
    + "\nNote: No performance warning level has been recorded\nNote: No CPU power status has been recorded"
)


def same_path(a, b):
    """The source of identical H and S proposals is just a logged label."""

    def normalized(r):
        return [("schema" if s == "header" else s, *rest[:-1]) for s, *rest in r["log"]]

    return a["ids"] == b["ids"] and normalized(a) == normalized(b)


def position(row, i):
    start = 0
    for number, step in enumerate(row["log"], 1):
        end = start + step[4]
        if start <= i < end:
            return dict(
                step=number,
                offset=i - start + 1,
                source=step[0],
                matched=(i - start) < step[3],
                token=row["ids"][i],
            )
        start = end
    check(i == start, "invalid divergence")
    return None


def mismatch(a, b):
    if a["ids"] == b["ids"]:
        return None
    p, q = a["ids"], b["ids"]
    i = next((k for k, (u, v) in enumerate(zip(p, q)) if u != v), min(len(p), len(q)))
    desc = dict(
        model=a["model"],
        suite=a["suite"],
        id=a["id"],
        rep=a["rep"],
        left=a["method"],
        right=b["method"],
        index=i + 1,
        before=position(a, i),
        after=position(b, i),
        same_text=a["text"] == b["text"],
    )
    for key in ("done", "valid", "ok", "strict", "semantic"):
        desc[key] = [a[key], b[key]]
    desc["parsed"] = [bool(a["action"]), bool(b["action"])]
    desc["same_action"] = a["action"] == b["action"] if all(desc["parsed"]) else None
    return desc


def example(r):
    return dict(
        ns=r["ns"],
        strict=r["strict"],
        done=r["done"],
        ids_sha=r["ids_sha"],
        ids=r["ids"],
        text=r["text"],
        emitted=[v[4] for v in r["log"]],
        source=[v[0] for v in r["log"]],
        elapsed=[v[-1] for v in r["log"]],
        matched=[v[3] for v in r["log"]],
        offer=r["log"][1][1] if len(r["log"]) > 1 else [],
    )


def first(r):
    return r["log"][1][0] if len(r["log"]) > 1 else "stop"


def process(events, index):
    records = defaultdict(dict)
    for e in events:
        key = tuple(e[k] for k in ("model", "id", "rep", "method"))
        check(key in index, "row mismatch", key)
        r = index.pop(key)
        check(
            all(
                r[k] == e[k]
                for k in (
                    "number",
                    "ns",
                    "done",
                    "ids_sha",
                    "block",
                    "prompt_len",
                    "suite",
                    "slot",
                )
            )
            and r["text_sha"] == digest(e["text"])
            and len(e["log"]) == r["rounds"],
            "record drift",
            key,
        )
        records[e["id"], e["rep"]][e["method"]] = e | {
            k: r[k] for k in ("ok", "valid", "strict", "semantic", "action")
        }
    counters = Counter()
    diffs = []
    examples = {}
    for (uid, rep), entry in sorted(records.items()):
        a, d, s = [entry[k] for k in ("ar", "dflash", "schema")]
        suite = d["suite"]
        control = methods(suite)[-1]
        c = entry[control]
        counters["pairs"] += 1
        counters["ids"] += sum(len(v["ids"]) for v in entry.values())
        counters["steps"] += sum(len(v["log"]) for v in entry.values())
        counters["anchor_disagreement"] += (
            len({v["ids"][0] for v in entry.values()}) != 1
        )
        if rep == 0:
            for k, v in entry.items():
                second = records[uid, 1][k]
                counters["repeat_comparisons"] += 1
                counters["repeat_trace_diff"] += not same_path(v, second)
                counters["repeat_ids_diff"] += v["ids"] != second["ids"]
        if first(s) == "dflash":
            counters["fallback"] += 1
            counters["fallback_trace_diff"] += not same_path(d, s)
        if control == "header":
            if c["hint"] == s["hint"]:
                counters["same_hint"] += 1
                counters["same_hint_trace_diff"] += not same_path(c, s)
                counters["same_hint_ids_diff"] += c["ids"] != s["ids"]
        else:
            if first(c) == "wrong":
                counters["attempted_r"] += 1
                step = c["log"][1]
                if step[3]:
                    counters["accepted_eos"] += 1
                else:
                    counters["rejections"] += 1
                    for other in (a, d):
                        method = other["method"]
                        counters[f"correction_diff_{method}"] += (
                            other["ids"][1:2] != c["ids"][1:2]
                        )
                        counters[f"end_diff_{method}"] += other["ids"] != c["ids"]
            if uid.rsplit("-", 1)[1] in ("00", "0"):
                examples.setdefault(uid, {})[str(rep)] = {
                    k: example(v) for k, v in entry.items()
                }
        for left, right in comparisons(suite):
            delta = mismatch(entry[left], entry[right])
            if delta:
                diffs.append(delta)
    return counters, diffs, examples


def selected_estimate(cases, ids, weights, values):
    groups = sorted({cases[i].group for i in ids})
    ix = {g: j for j, g in enumerate(groups)}
    subset = sorted(values)
    if not subset:
        return dict(n=0, groups=0, draws=0, saved_ms=None)
    ids_idx = np.array([ix[cases[k].group] for k in subset], dtype=np.int64)
    x = np.array([values[k] for k in subset], dtype=float).reshape(-1, 1)
    p, b = grouped(x, ids_idx, weights)
    count = len(set(ids_idx))
    result = (
        ci(p[0], b[:, 0])
        if count >= 2
        else dict(estimate=float(p[0]), low=None, high=None)
    )
    return dict(n=len(subset), groups=count, draws=len(b), saved_ms=result)


def cohorts(data, cases, draws=DRAWS):
    table = defaultdict(lambda: defaultdict(dict))
    for (m, i, rep, method), r in data.items():
        table[m, cases[i].suite][i][rep, method] = r
    total = {m: {} for m in MODELS}
    for d, seed in SEEDS.items():
        labels = sorted({x.group for x in cases.values() if domain(x.suite) == d})
        weights = draw_weights(labels, seed, draws)
        for s in SUITES:
            if domain(s) != d:
                continue
            ids = sorted(i for i, x in cases.items() if x.suite == s)
            control = methods(s)[-1]
            for m in MODELS:
                by_id = table[m, s]
                check(sorted(by_id) == ids, "cohort rows")
                cols = {
                    k: {}
                    for k in (
                        ("equal", "different")
                        if s == "bfcl"
                        else ("rejected", "rejected_applicable", "schema_fallback")
                    )
                }
                for uid in ids:
                    t = by_id[uid]

                    def saved(left, right):
                        return (
                            sum(t[r, left]["ns"] - t[r, right]["ns"] for r in (0, 1))
                            / 2e6
                        )

                    if s == "bfcl":
                        label = "equal" if t[0, "schema"]["same_hint"] else "different"
                        cols[label][uid] = saved(control, "schema")
                    else:
                        if all(
                            t[r, "wrong"]["first"] == "wrong"
                            and t[r, "wrong"]["accepted"] == 0
                            for r in (0, 1)
                        ):
                            cols["rejected"][uid] = saved("dflash", "wrong")
                            if all(
                                t[r, k]["agree"] and t[r, k]["first"] == k
                                for r in (0, 1)
                                for k in ("dflash", "schema", "wrong")
                            ):
                                cols["rejected_applicable"][uid] = saved(
                                    "dflash", "wrong"
                                )
                        if all(t[r, "schema"]["first"] == "dflash" for r in (0, 1)):
                            cols["schema_fallback"][uid] = saved("dflash", "schema")
                total[m][s] = {
                    k: selected_estimate(cases, ids, weights, v)
                    for k, v in cols.items()
                }
        del weights
    return total


def main(raw, source, dest):
    pin = verify()
    guard = check_seal()
    forecast = read(ROOT / "prep/forecast.json")
    validate(pin)
    secondary = read(ROOT / "prep/secondary.json")
    check(
        secondary["frozen"] == pin
        and all(sha(ROOT / f) == h for f, h in secondary["files"].items()),
        "additional protocol",
    )
    cut = datetime.fromisoformat(forecast["utc"])
    check(datetime.fromisoformat(secondary["utc"]) < cut, "secondary chronology")
    active = read(PIN)
    index = {(r["model"], r["id"], r["rep"], r["method"]): r for r in rows(source)}
    check(len(index) == 63616 == sum(1 for _ in rows(source)), "incomplete rows")
    cells = cohorts(index, layout())
    states = Counter()
    load = []
    extra = []
    periods = []
    differences = []
    sums = Counter()
    models = {}
    stages = {}
    guards = set()
    for m in MODELS:
        _, features, plan, meta = inputs(m)
        counters = {s: Counter() for s in SUITES}
        examples = {}
        loaded = set()
        for b in plan:
            loc = folder(raw, b)
            run = committed(loc, b, pin)
            check(run, "absent block")
            guards.add(run / "accepted.json")
            extra.extend(
                sorted(
                    p.relative_to(raw).as_posix() for p in loc.glob("try-*") if p != run
                )
            )
            start = read(run / "begin.json")
            end = read(run / "end.json")
            check(
                start["machine"]
                == active["models"][m]["pilots"]["pair"]["environment"],
                "machine",
            )
            check(start["guard"] == (guard if b["phase"] else None), "forecast seal")
            loaded.add(tuple(start["stages"]))
            for e in (start["before"], end["after"]):
                states[e["thermal"]] += 1
                load.append(e["load"][0])
                check("AC Power" in e["power"], "AC")
            t0, t1 = (
                datetime.fromisoformat(x["utc"])
                for x in (start["before"], end["after"])
            )
            check(t1 < cut if b["phase"] == 0 else cut < t0, "chronology")
            periods.append((t0, t1, b["phase"]))
            events = load_block(run / "events.jsonl.gz")
            check_block(events, b, features, meta)
            counts, changes, samples = process(events, index)
            counters[b["suite"]].update(counts)
            differences.extend(changes)
            examples.update(samples)
        check(
            len(examples) == 7 and all(len(x) == 2 for x in examples.values()),
            "examples",
        )
        stages[m] = sorted(loaded)
        for s, c in counters.items():
            sums.update(c)
            sample = cells[m][s]
            if s == "bfcl":
                check(c["same_hint"] == 2 * sample["equal"]["n"], "equal H=S")
            else:
                check(c["attempted_r"] == c["accepted_eos"] + c["rejections"], "EOS")
        models[m] = dict(counts=counters, cohorts=cells[m], examples=examples)
    check(
        not index and sums["pairs"] == 15904 and sums["repeat_comparisons"] == 31808,
        "coverage",
    )
    check(
        guards == set(raw.glob("*/block-*/try-*/accepted.json")), "unexpected records"
    )
    periods.sort()
    check(
        len(periods) == 664 and all(p[1] < q[0] for p, q in zip(periods, periods[1:])),
        "non-overlapping blocks",
    )
    last_train = max(end for _, end, p in periods if p == 0)
    first_test = min(begin for begin, _, p in periods if p == 1)
    meta = dict(
        pin=pin,
        secondary=sha(ROOT / "prep/secondary.json"),
        guard=guard,
        source=sha(source),
        first=periods[0][0].isoformat(),
        last=periods[-1][1].isoformat(),
        source_end=last_train.isoformat(),
        transfer_start=first_test.isoformat(),
        forecast=forecast["utc"],
        blocks=len(periods),
        ac_samples=len(load),
        thermal=states,
        other_thermal=len(load) - states[NOMINAL],
        load_1m=[min(load), mean(load), max(load)],
        other_attempts=extra,
        stages=stages,
    )
    write(dest / "divergences.jsonl", differences, lines=True)
    doc = dict(
        meta=meta,
        counts=sums,
        models=models,
        divergences=len(differences),
        differences_sha=sha(dest / "divergences.jsonl"),
    )
    write(dest / "traces.json", doc)
    print(
        len(periods),
        "blocks",
        sums["steps"],
        "steps",
        sums["ids"],
        "output IDs",
        sha(dest / "traces.json"),
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=ROOT / "raw")
    cli.add_argument("--rows", type=Path, default=ROOT / "derived/rows.jsonl")
    cli.add_argument("--out", type=Path, default=ROOT / "derived")
    args = cli.parse_args()
    main(args.raw, args.rows, args.out)
