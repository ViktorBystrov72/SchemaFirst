"""Sensitivity to the very first task of a block. Never filter primary estimates."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import math

import numpy as np

from assets import ROOT, MODELS, SUITES, check, rows, sha, read, write
from effects import DRAWS, SEEDS, ci, draw_weights, load
from plan import slots
from predict import domain, layout

PLAN = ROOT / "data/plan.jsonl"
PROTOCOL = ROOT / "protocol/order.md"


def positions(table):
    first = {m: {} for m in MODELS}
    counts = Counter()
    observed = set()
    for block in rows(PLAN):
        model, suite = block["model"], block["suite"]
        key = block["first"][0]
        uid, method = key
        check(uid not in first[model], "repeated first task")
        first[model][uid] = method
        counts[method] += 1
        order = list(slots(block))
        check(
            order[0] == (uid, method, 0, 0) and order[-1] == (uid, method, 1, 3),
            "partner boundary",
        )
        for uid, method, r, slot in order:
            record = table[model, suite, method][uid, r]
            k = (model, suite, uid, method, r)
            check(
                k not in observed
                and record["slot"] == slot
                and record["number"] == block["number"],
                "misassigned row",
                k,
            )
            observed.add(k)
    check(
        len(observed) == 63616
        and sum(map(len, first.values())) == 664
        and counts["dflash"] == 166
        and counts["schema"] == 174,
        "coverage",
    )
    return first, dict(counts)


def restricted(rows_in, keep, idx, weights):
    """First value is the point estimate. Same draws in both samples."""
    items = np.array(rows_in, dtype=np.float64)
    check(
        items.shape == (len(idx), 4) and len(keep) == len(idx) and np.all(items > 0),
        "paired clocks",
    )
    by_group = np.zeros((weights.shape[1], 5))
    np.add.at(
        by_group,
        idx,
        np.column_stack((items, np.ones(len(idx)))) * np.array(keep)[:, None],
    )
    sums = np.vstack([by_group.sum(axis=0), weights @ by_group])
    valid = sums[:, 4] > 0
    check(valid[0] and np.any(valid[1:]), "empty sensitivity")
    n = sums[valid, 4]
    d0, s0, d1, s1 = sums[valid, :4].T
    estimates = {
        "saved_ms": (d0 + d1 - s0 - s1) / (2 * 1e6 * n),
        "throughput_pct": 100 * ((d0 + d1) / (s0 + s1) - 1),
        "rep0_ms": (d0 - s0) / (1e6 * n),
        "rep1_ms": (d1 - s1) / (1e6 * n),
    }
    return estimates, valid


def estimate(observations, keep, idx, weights):
    all_rows, included = restricted(observations, [True] * len(keep), idx, weights)
    rest, valid = restricted(observations, keep, idx, weights)
    check(np.all(included), "missing groups")

    def summary(values):
        return {k: ci(x[0], x[1:]) for k, x in values.items()}

    delta = {k: rest[k] - all_rows[k][valid] for k in rest}
    return dict(
        questions=len(keep),
        omitted=len(keep) - sum(keep),
        remaining=sum(keep),
        draws=len(weights),
        supported=int(valid[1:].sum()),
        all=summary(all_rows),
        subset=summary(rest),
        change=summary(delta),
    )


def decision(band):
    return "S" if band["low"] > 0 else "D" if band["high"] < 0 else "overlap"


def run(source, effects):
    cases = layout()
    series = load(rows(source), cases)
    baseline = read(effects)
    check(baseline["source"] == sha(source), "effects do not match rows")
    first, counts = positions(series)
    models = {m: {} for m in MODELS}
    flips = []
    labels = []
    for g, seed in SEEDS.items():
        groups = sorted({c.group for c in cases.values() if domain(c.suite) == g})
        numbering = {k: i for i, k in enumerate(groups)}
        weights = draw_weights(groups, seed)
        for suite in SUITES:
            if domain(suite) != g:
                continue
            ids = sorted(u for u, c in cases.items() if c.suite == suite)
            index = [numbering[cases[u].group] for u in ids]
            for m in MODELS:
                observations = [
                    [
                        series[m, suite, method][uid, r]["ns"]
                        for r in (0, 1)
                        for method in ("dflash", "schema")
                    ]
                    for uid in ids
                ]
                keep = [u not in first[m] for u in ids]
                calc = estimate(observations, keep, index, weights)
                base = baseline["cells"][m][suite]["pairs"]["dflash__schema"]
                for k in ("saved_ms", "throughput_pct"):
                    for field in ("estimate", "low", "high"):
                        check(
                            math.isclose(
                                calc["all"][k][field], base[k][field], abs_tol=1e-8
                            ),
                            "primary estimate mismatch",
                            m,
                            suite,
                            k,
                            field,
                        )
                a, b = (calc[s]["saved_ms"] for s in ("all", "subset"))
                if a["estimate"] * b["estimate"] < 0:
                    flips.append([m, suite])
                if decision(a) != decision(b):
                    labels.append([m, suite, decision(a), decision(b)])
                calc["first_methods"] = dict(
                    Counter(first[m][u] for u in ids if u in first[m])
                )
                models[m][suite] = calc
        del weights
    check(
        sum(cell["omitted"] for group in models.values() for cell in group.values())
        == 664
        and len(models) == 8
        and all(len(g) == 8 for g in models.values()),
        "excluded counts",
    )
    return dict(
        source=sha(source),
        effects=sha(effects),
        protocol=sha(PROTOCOL),
        plan=sha(PLAN),
        draws=DRAWS,
        first=counts,
        opposite_sign=flips,
        changed_interval=labels,
        models=models,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--rows", type=Path, default=ROOT / "derived/rows.jsonl")
    cli.add_argument("--effects", type=Path, default=ROOT / "derived/effects.json")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(not args.out.exists(), "choose a new destination")
    result = run(args.rows, args.effects)
    write(args.out, result)
    print(
        "Order checks",
        result["first"],
        len(result["opposite_sign"]),
        len(result["changed_interval"]),
    )
