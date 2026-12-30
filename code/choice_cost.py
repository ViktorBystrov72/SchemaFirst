"""Separate optional calibration and in-memory selection cost measurement."""

from __future__ import annotations

import gc
import hashlib
import math
import platform
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from assets import ROOT, MODELS, SUITES, check, read, rows, sha, utc, write
from predict import apply_ridge, layout, features
from run import check_seal
from completed import measurement_host
from ledger import verify
from secondary import validate

PLAN = ROOT / "prep/calibration.json"
REPEATS = 100
BUDGET = 8
SEED = 886309


def allocate(cases):
    """Use only public group/fold labels. Same selection for all model sizes."""
    out = {}
    for suite in SUITES:
        ids = sorted(uid for uid, t in cases.items() if t.suite == suite)
        representatives = {}
        for uid in ids:
            representatives.setdefault(cases[uid].group, uid)
        plans = []
        for fold in range(4):
            eligible = [
                g for g, uid in representatives.items() if cases[uid].fold != fold
            ]
            check(len(eligible) >= BUDGET, "not enough calibration groups", suite, fold)
            samples = []
            for index in range(REPEATS + 1):

                def order(g):
                    return hashlib.sha256(
                        f"{SEED}:{index}:{fold}:{g}".encode()
                    ).digest()

                sample = sorted(eligible, key=order)[:BUDGET]
                samples.append([representatives[g] for g in sample])
            plans.append(samples)
        out[suite] = plans
    # Same graph or filter across representations.
    chosen = {}
    for s, plans in out.items():
        groups = [
            [[cases[u].group for u in sample] for sample in fold] for fold in plans
        ]
        domain = s.split("_")[0]
        check(groups == chosen.setdefault(domain, groups), "group selection", s)
    return out


def plans(*, freeze=False):
    if freeze:
        check(
            not (ROOT / "prep/forecast.json").exists()
            and not any((ROOT / "raw").glob("*/block-*/try-*")),
            "late declaration",
        )
    validate(verify(), initialize=freeze)
    return read(PLAN)["lists"]


def paired_durations(source, cases):
    durations = {}
    for r in rows(source):
        if r["method"] not in ("schema", "dflash"):
            continue
        m, uid, rep, method = (r[k] for k in ("model", "id", "rep", "method"))
        addr = m, uid, rep, method
        check(
            m in MODELS
            and r["suite"] == cases[uid].suite
            and rep in (0, 1)
            and addr not in durations
            and type(r["ns"]) is int
            and r["ns"] > 0,
            "bad pair",
            addr,
        )
        durations[addr] = r["ns"]
    check(len(durations) == 4 * len(cases) * len(MODELS), "missing durations")
    return durations


def choose(train, model, sample):
    d, s = (
        sum(train[model, uid, r, method] for uid in sample for r in (0, 1))
        for method in ("dflash", "schema")
    )
    return s < d, d + s


def static_choice(record):
    key, chosen, _, _, _, _ = record
    return chosen[key]


def forecast_choice(record):
    _, _, fit, p, length, w = record
    k = length - 1
    return (
        apply_ridge(fit, (math.log(p), math.log1p(k), k / (w - 1), k / math.sqrt(p)))
        > 0
    )


def classify(func, ordered):
    return [func(item) for item in ordered]


def timed(func, inputs):
    start = perf_counter_ns()
    result = classify(func, inputs)
    return result, perf_counter_ns() - start


def experiment(source):
    hardware = measurement_host(source)
    seal = check_seal()
    design = plans()
    cases = layout()
    input_map = features(rows(ROOT / "data/features.jsonl"), cases)
    train = paired_durations(source, cases)
    selections = [
        {(m, s): choose(train, m, design[s][f][0])[0] for m in MODELS for s in SUITES}
        for f in range(4)
    ]
    saved = ROOT / "output/prediction"
    fits = read(saved / "model.json")["folds"]
    records = []
    expected = {"ridge": [], "calibrated": []}
    for r in rows(saved / "predictions.jsonl"):
        m, uid, fold, s = (r[k] for k in ("model", "id", "fold", "suite"))
        x = input_map[m, uid]
        check(
            (x.case.fold, x.case.suite, x.prompt, x.prefix, x.width)
            == (fold, s, r["prompt_len"], r["prefix_len"], r["block"]),
            "features disagree",
        )
        records.append(
            ((m, s), selections[fold], fits[fold]["ridge"], x.prompt, x.prefix, x.width)
        )
        expected["ridge"].append(r["y_hat"]["ridge"] > 0)
        # Calculate the literal selection again without calling the timed lookup.
        sample = design[s][fold][0]
        diff = sum(
            train[m, u, j, "dflash"] - train[m, u, j, "schema"]
            for u in sample
            for j in range(2)
        )
        expected["calibrated"].append(diff > 0)
    n = len(records)
    check(n == 7952, "unexpected count")
    funcs = {"ridge": forecast_choice, "calibrated": static_choice}
    for _ in range(2):
        for k, fn in funcs.items():
            check(classify(fn, records) == expected[k], "warmup mismatch", k)
    costs = defaultdict(list)
    started = utc()
    gc.collect()
    for j in range(50):
        for k in tuple(funcs) if j % 2 == 0 else tuple(reversed(funcs)):
            choices, elapsed = timed(funcs[k], records)
            check(choices == expected[k], "selection mismatch", k, j)
            costs[k].append(elapsed)
    end = utc()
    summary = describe(costs, n)
    return dict(
        first=started,
        last=end,
        hardware=hardware,
        python=platform.python_version(),
        system=platform.platform(),
        decoder="none",
        inputs=sha(source),
        pin=seal,
        plan=sha(PLAN),
        code=sha(Path(__file__)),
        n=n,
        loops=50,
        positive={k: sum(v) for k, v in expected.items()},
        mean_per_loop_ns=summary,
        loop_ns=costs,
    )


def describe(costs, n):
    result = {}
    for k in ("ridge", "calibrated"):
        seq = costs[k]
        check(
            len(seq) == 50 and all(type(t) is int and t > 0 for t in seq), "timing", k
        )
        v = [t / n for t in seq]
        lo, hi = np.quantile(v, [0.05, 0.95], method="linear")
        result[k] = dict(
            median=median(v), ns=round(median(v)), p05=float(lo), p95=float(hi)
        )
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--rows", type=Path, help="Completed replay table for --measure")
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument("--measure", type=Path)
    args = cli.parse_args()
    if args.measure and not args.rows:
        cli.error("--measure requires --rows from a completed replay")
    if args.measure:
        check(
            not args.measure.exists() and not args.measure.is_symlink(),
            "cost file already exists",
        )
        result = experiment(args.rows)
        check(result["hardware"] == measurement_host(args.rows), "CPU changed")
        write(args.measure, result)
        print(result["mean_per_loop_ns"])
    else:
        plans(freeze=args.freeze)
        print(sha(PLAN))
