"""BFCL sensitivity to label and schema conflicts, without changing any score.

The criterion here is existential over complete JSON strings of unrestricted
length, under the local, fieldwise scorer. Never use this diagnostic to train a
predictor, select a decoder or discard attempts in the primary comparisons.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import math

import numpy as np

from assets import ROOT, MODELS, check, read, rows, sha, write
from cases import load_cases, digest
from quality import _schema_ok, load_answers, score
from effects import CORE, DRAWS, SEEDS, ci, contrast, draw_weights, gains, grouped, load
from predict import layout

PREVIOUS = "4b297ff495d5ec9dd3edee57901fedf397969ac3d6bb4eb6fa40c99718faadbc"
PAIRS = (("ar", "dflash"), ("dflash", "schema"), ("header", "schema"))
FIELDS = ("saved_ms", "throughput_pct", "ok_change_pp", "strict_change_pp")


def witness(case, target, strict):
    """Return a satisfying call or the exhaustive list of blocking field names."""
    (tool,) = case["catalog"]
    params, gold = tool["parameters"], target["gold"]
    check(params["type"] == "object" and "enum" not in params, "non-separable root")
    check(all(isinstance(v, list) for v in gold.values()), "invalid reference")
    required = set(params.get("required", [])) | {
        k for k, v in gold.items() if "" not in v
    }
    props = params.get("properties", {})
    values, failures = {}, []
    for key in sorted(required):
        allowed = [
            v
            for v in gold.get(key, [])
            if not strict or (key in props and _schema_ok(v, props[key]))
        ]
        if allowed:
            values[key] = allowed[0]
        else:
            failures.append(key)
    if failures:
        return None, failures
    call = {"name": tool["name"], "arguments": values}
    outcome = score(case, target, json.dumps(call, allow_nan=False), True)
    check(outcome["strict" if strict else "ok"], "invalid witness")
    return call, []


def masks(previous=None):
    prompts, targets = load_cases(), load_answers()
    ids = sorted(uid for uid, case in prompts.items() if case["suite"] == "bfcl")
    feasible = {"all": set(ids)}
    details = {}
    for criterion in ("ok", "strict"):
        failures, witnesses = {}, {}
        for uid in ids:
            call, fields = witness(prompts[uid], targets[uid], criterion == "strict")
            if call is None:
                failures[uid] = fields
            else:
                witnesses[uid] = digest(call)
        details[criterion] = dict(
            excluded=failures, feasible=len(witnesses), witnesses_sha=digest(witnesses)
        )
        feasible[criterion] = set(witnesses)
    check(feasible["strict"] <= feasible["ok"] <= feasible["all"], "sets")
    check(
        [len(feasible[k]) for k in ("all", "ok", "strict")] == [658, 656, 632],
        "unexpected sample",
    )
    if previous is not None:
        check(sha(previous) == PREVIOUS, "prior analysis changed")
        old = read(previous)["labels"]["single"]
        for key, field in (("ok", "impossible_ids"), ("strict", "conflicts_ids")):
            check(
                sorted(details[key]["excluded"]) == sorted(old[field]),
                "previous exclusions",
                key,
            )
    return feasible, details


def validate_observed(uid, item, feasible):
    for key in ("ok", "strict"):
        check(not item[key] or uid in feasible[key], "impossible credit", key, uid)


def compare(sub, full):
    result = {}
    for k in FIELDS:
        check(len(sub[k]) == len(full[k]) and len(sub[k]) > 1, "paired resampling")
        delta = sub[k] - full[k]
        result[k] = ci(delta[0], delta[1:])
    return result


def estimates(series, model, uids, cases, index, weights, feasible):
    order = [(uid, rep) for uid in sorted(uids) for rep in (0, 1)]
    groups = [cases[uid].group for uid, _ in order]
    idx = np.asarray([index[g] for g in groups], dtype=np.int64)
    point, items, counts, pairs, samples = {}, {}, {}, {}, {}
    for method in ("ar", "dflash", "header", "schema"):
        data = series[model, "bfcl", method]
        selected = items[method] = [data[k] for k in order]
        for (uid, _), item in zip(order, selected, strict=True):
            validate_observed(uid, item, feasible)
        values = np.array(
            [[item[k] for k in CORE] for item in selected], dtype=np.float64
        )
        avg, draws = grouped(values, idx, weights)
        check(len(draws) == len(weights), "empty draw in label sensitivity")
        point[method] = np.vstack((avg, draws))
        counts[method] = {
            k: sum(item[k] for item in selected)
            for k in ("done", "valid", "ok", "strict")
        }
    for left, right in PAIRS:
        pair = left + "__" + right
        raw = contrast(point[left], point[right])
        samples[pair] = {key: raw[key] for key in FIELDS}
        report = {k: ci(v[0], v[1:]) for k, v in samples[pair].items()}
        report["outcomes"] = {
            k: gains(items[left], items[right], groups, k) for k in ("strict", "ok")
        }
        for k in ("ok", "strict"):
            flips = report["outcomes"][k]
            change = counts[right][k] - counts[left][k]
            check(
                flips["gained"] - flips["lost"] == change
                and math.isclose(
                    change * 100 / len(order), raw[k + "_change_pp"][0], abs_tol=1e-10
                ),
                "credit totals",
            )
        pairs[pair] = report
    return dict(
        questions=len(uids),
        groups=len(set(groups)),
        attempts_per_method=len(order),
        methods=counts,
        pairs=pairs,
    ), samples


def run(source, effects, previous=None):
    feasible, details = masks(previous)
    cases = layout()
    series = load((r for r in rows(source) if r["suite"] == "bfcl"), cases)
    check(
        len(series) == 32 and all(len(v) == 1316 for v in series.values()),
        "missing BFCL attempts",
    )
    primary = read(effects)
    check(
        primary["source"] == sha(source)
        and primary["draws"] == DRAWS
        and primary["seeds"]["bfcl"] == SEEDS["bfcl"],
        "primary input mismatch",
    )
    labels = sorted({cases[uid].group for uid in feasible["all"]})
    check(len(labels) == 550, "unexpected grouping")
    index = {g: i for i, g in enumerate(labels)}
    weights = draw_weights(labels, SEEDS["bfcl"])
    models = {}
    for model in MODELS:
        views = models[model] = {}
        views["all"], full = estimates(
            series, model, feasible["all"], cases, index, weights, feasible
        )
        for pair, report in views["all"]["pairs"].items():
            base = primary["cells"][model]["bfcl"]["pairs"][pair]
            for key in FIELDS:
                check(
                    all(
                        math.isclose(x, base[key][name], abs_tol=1e-8)
                        for name, x in report[key].items()
                    ),
                    "primary mismatch",
                    model,
                    pair,
                    key,
                )
            for key, value in report["outcomes"].items():
                check(value == base["outcomes"][key], "transitions", model, pair, key)
        for criterion in ("ok", "strict"):
            views[criterion], draws = estimates(
                series, model, feasible[criterion], cases, index, weights, feasible
            )
            for pair, report in views[criterion]["pairs"].items():
                report["subset_minus_all"] = compare(draws[pair], full[pair])
    return dict(
        source=sha(source),
        effects=sha(effects),
        previous=PREVIOUS if previous else None,
        protocol=sha(ROOT / "protocol/eligibility.md"),
        draws=DRAWS,
        seed=SEEDS["bfcl"],
        criteria=details,
        models=models,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--rows", type=Path, default=ROOT / "derived/rows.jsonl")
    cli.add_argument("--effects", type=Path, default=ROOT / "derived/effects.json")
    cli.add_argument(
        "--previous", type=Path, help="Optional reference from the earlier study"
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(not args.out.exists(), "choose a new destination")
    result = run(args.rows, args.effects, args.previous)
    write(args.out, result)
    print(
        "Eligible questions:", {k: v["feasible"] for k, v in result["criteria"].items()}
    )
