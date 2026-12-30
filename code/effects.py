"""Primary estimates from whole request pairs. No exclusions for correctness."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
from math import expm1, log
from pathlib import Path

import numpy as np

from assets import ROOT, MODELS, SUITES, check, rows, sha, write
from plan import methods
from predict import domain, layout, FAMILIES

DRAWS = 20_000
SEEDS = {"bfcl": 886306, "graph": 886307, "sql": 886308}
QUALITY = ("done", "valid", "ok", "strict", "ordered", "semantic")
COUNTS = (
    "ns",
    "prepare_ns",
    "ready_ns",
    "prefill_ns",
    "first_ns",
    "last_ns",
    "rounds",
    "length",
    "accepted",
    "offered",
    "total_accepted",
    "drafts",
    "target_nodes",
    "peak",
    "base",
)
CORE = ("ns", "rounds", "strict", "ok", "accepted", "length")
RATIOS = (("ar", "dflash"), ("ar", "schema"), ("dflash", "schema"))


def comparisons(suite):
    extra = (
        (("dflash", "header"), ("header", "schema"))
        if suite == "bfcl"
        else (("dflash", "wrong"), ("wrong", "schema"))
    )
    return (*RATIOS, *extra)


def load(source, cases):
    table = defaultdict(dict)
    for r in source:
        m, uid, s, rep, method = (
            r[k] for k in ("model", "id", "suite", "rep", "method")
        )
        check(
            m in MODELS
            and cases[uid].suite == s
            and rep in (0, 1)
            and method in methods(s),
            "wrong address",
        )
        dest = table[m, s, method]
        check(
            (uid, rep) not in dest and type(r["ns"]) is int and r["ns"] > 0,
            "duplicate or invalid time",
        )
        check(
            all(type(r[q]) is bool for q in QUALITY)
            and (not r["strict"] or (r["ok"] and r["done"] and r["valid"])),
            "quality",
        )
        dest[uid, rep] = r
    return table


def draw_weights(labels, seed, draws=DRAWS):
    """One multiplicity per group, shared across all cells within the domain."""
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(labels)
    weights = np.empty((draws, n), dtype=np.float64)
    for start in range(0, draws, 512):
        k = min(512, draws - start)
        selected = rng.integers(0, n, size=(k, n), dtype=np.int64)
        weights[start : start + k] = np.bincount(
            (selected + n * np.arange(k)[:, None]).ravel(), minlength=k * n
        ).reshape(k, n)
    return weights


def ci(point, values):
    check(np.all(np.isfinite(values)) and len(values) > 0, "invalid sample")
    lo, hi = np.quantile(values, [0.025, 0.975], method="linear")
    return {"estimate": float(point), "low": float(lo), "high": float(hi)}


def contrast(a, b):
    """a and b contain columns ns, rounds, strict, ok, accepted, length."""
    check(np.all(b[..., 0] > 0), "zero time")
    v = a - b
    return {
        "saved_ms": v[..., 0] / 1e6,
        "throughput_pct": v[..., 0] / b[..., 0] * 100,
        "latency_pct": v[..., 0] / a[..., 0] * 100,
        "passes_saved": v[..., 1],
        "strict_change_pp": -100 * v[..., 2],
        "ok_change_pp": -100 * v[..., 3],
        "extra_first_tokens": -v[..., 4],
        "length_change": -v[..., 5],
    }


def grouped(values, idx, weights):
    """Return unweighted estimate and bootstrap samples preserving question weight."""
    n = weights.shape[1]
    total = np.zeros((n, values.shape[-1]))
    np.add.at(total, idx, values)
    count = np.bincount(idx, minlength=n)
    denom = weights @ count.astype(float)
    valid = denom > 0
    check(np.all(np.abs(total).sum(axis=0) < 2**53), "precision budget")
    sums = weights @ total
    return total.sum(axis=0) / len(idx), sums[valid] / denom[valid, None]


def metrics(items):
    n = len(items)
    check(n and n % 2 == 0, "unpaired")
    times = sorted(r["ns"] for r in items)
    pos = Counter(r["slot"] for r in items)
    check(len(pos) == 4 and set(pos.values()) == {n // 4}, "method slot imbalance")
    result = dict(n=n, **{k: sum(x[k] for x in items) for k in QUALITY})
    result["means"] = {k: sum(x[k] for x in items) / n for k in COUNTS}
    result["max_peak"] = max(x["peak"] for x in items)
    result["max_above_base"] = max(x["peak"] - x["base"] for x in items)
    result["median_ms"], result["p95_ms"] = np.quantile(times, [0.5, 0.95]) / 1e6
    result["first_sources"] = dict(Counter(x["first"] for x in items))
    result["different_repeats"] = sum(
        a["ids_sha"] != b["ids_sha"]
        for a, b in zip(items[::2], items[1::2], strict=True)
    )
    return result


def gains(a, b, groups, key):
    loss = [x[key] and not y[key] for x, y in zip(a, b, strict=True)]
    gain = [not x[key] and y[key] for x, y in zip(a, b, strict=True)]
    g_lost = set(g for g, v in zip(groups, loss, strict=True) if v)
    g_gain = set(g for g, v in zip(groups, gain, strict=True) if v)
    return dict(
        lost=sum(loss),
        gained=sum(gain),
        groups_lost=len(g_lost),
        groups_gained=len(g_gain),
        loss_upper_pct_if_zero=None
        if g_lost
        else -100 * expm1(log(0.05) / len(set(groups))),
    )


def paired(a, b, groups, idx, weights):
    """Report inequivalent IDs even when both outputs render the same text."""
    pairs = list(zip(a, b, strict=True))
    ids = np.array([x["ids_sha"] == y["ids_sha"] for x, y in pairs])
    text = [x["text_sha"] == y["text_sha"] for x, y in pairs]
    savings = [x["ns"] - y["ns"] for x, y in pairs]
    mean = [s + t for s, t in zip(savings[::2], savings[1::2], strict=True)]
    parsed = [(x, y) for x, y in pairs if x["action"] and y["action"]]
    subset = np.repeat((ids[::2] & ids[1::2]), 2)
    result = dict(
        pairs=len(a),
        questions=len(a) // 2,
        groups=len(set(groups)),
        faster_questions=sum(x > 0 for x in mean),
        ties_questions=sum(x == 0 for x in mean),
        repeat_ms=[sum(savings[i::2]) / len(mean) / 1e6 for i in (0, 1)],
        same_ids=int(ids.sum()),
        same_text=sum(text),
        same_text_other_ids=sum(
            t and not equal for t, equal in zip(text, ids, strict=True)
        ),
        both_parsed=len(parsed),
        same_action=sum(x["action"] == y["action"] for x, y in parsed),
        one_parsed=sum(bool(x["action"]) != bool(y["action"]) for x, y in pairs),
        outcomes={
            k: gains(a, b, groups, k)
            for k in ("strict", "valid", "ok", "semantic", "done")
        },
    )
    check(result["same_ids"] <= result["same_text"], "decoding conflict")
    if subset.any():
        xy = np.array([[x["ns"], y["ns"]] for x, y in pairs], dtype=np.float64)[subset]
        avg, bs = grouped(xy, idx[subset], weights)
        result["identical"] = dict(
            questions=len(xy) // 2,
            groups=len(set(idx[subset])),
            draws=len(bs),
            saved_ms=ci((avg[0] - avg[1]) / 1e6, (bs[:, 0] - bs[:, 1]) / 1e6),
            throughput_pct=ci(
                (avg[0] / avg[1] - 1) * 100, (bs[:, 0] / bs[:, 1] - 1) * 100
            ),
        )
    else:
        result["identical"] = None
    return result


def cell(table, model, s, cases, group_ix, weights):
    uids = sorted(k for k, c in cases.items() if c.suite == s)
    order = [(k, r) for k in uids for r in (0, 1)]
    groups = [cases[k].group for k, _ in order]
    idx = np.array([group_ix[g] for g in groups], dtype=np.int64)
    ordered = {}
    report = {}
    point = {}
    boot = {}
    for method in methods(s):
        data = table[model, s, method]
        check(len(data) == len(order), "missing method", model, s, method)
        obs = [data[k] for k in order]
        ordered[method] = obs
        report[method] = metrics(obs)
        values = np.array([[x[k] for k in CORE] for x in obs], dtype=np.float64)
        point[method], boot[method] = grouped(values, idx, weights)
        check(len(boot[method]) == len(weights), "empty group")
    stats = {}
    raw = {}
    for a, b in comparisons(s):
        left, right = ordered[a], ordered[b]
        single = contrast(point[a], point[b])
        series = contrast(boot[a], boot[b])
        fields = {k: ci(v, series[k]) for k, v in single.items()}
        item = paired(left, right, groups, idx, weights)
        for measure, change in [("ok", "ok_change_pp"), ("strict", "strict_change_pp")]:
            delta = item["outcomes"][measure]
            check(
                abs(
                    single[change] - 100 * (delta["gained"] - delta["lost"]) / len(left)
                )
                < 1e-8,
                "flip accounting",
            )
        check(
            abs(sum(item["repeat_ms"]) / 2 - single["saved_ms"]) < 1e-7,
            "replicate mean",
        )
        stats[a + "__" + b] = dict(**fields, **item)
        if (a, b) == ("dflash", "schema"):
            raw = series
    return dict(methods=report, pairs=stats), raw


def study(table, cases, draws=DRAWS):
    cells = {m: {} for m in MODELS}
    sizes = {}
    for domain_name, seed in SEEDS.items():
        labels = sorted(
            {c.group for c in cases.values() if domain(c.suite) == domain_name}
        )
        group_ix = {g: i for i, g in enumerate(labels)}
        weights = draw_weights(labels, seed, draws)
        for suite in SUITES:
            if domain(suite) != domain_name:
                continue
            contrast_sets = {}
            for m in MODELS:
                cells[m][suite], contrast_sets[m] = cell(
                    table, m, suite, cases, group_ix, weights
                )
            sizes[suite] = {}
            for members in FAMILIES.values():
                for small, large in combinations(members, 2):
                    diffs = {}
                    for field in ("saved_ms", "throughput_pct", "passes_saved"):

                        def value(m):
                            return cells[m][suite]["pairs"]["dflash__schema"][field][
                                "estimate"
                            ]

                        diffs[field] = ci(
                            value(large) - value(small),
                            contrast_sets[large][field] - contrast_sets[small][field],
                        )
                    sizes[suite][small + "__" + large] = diffs
        del weights
    return dict(seeds=SEEDS, draws=draws, cells=cells, larger_minus_smaller=sizes)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, default=ROOT / "derived/rows.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "derived/effects.json")
    args = p.parse_args()
    cases = layout()
    table = load(rows(args.rows), cases)
    result = study(table, cases)
    result["source"] = sha(args.rows)
    write(args.out, result)
    print("Cells", sum(map(len, result["cells"].values())), "sha256", sha(args.out))


if __name__ == "__main__":
    main()
