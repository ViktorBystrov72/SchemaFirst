"""Cross-fit a constant D/S decision from a fixed, disjoint pilot per deployment."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import csv
import math

import numpy as np

from assets import ROOT, MODELS, SUITES, check, read, rows, sha, write
from choice_cost import PLAN, REPEATS, choose, plans, describe
from effects import DRAWS, SEEDS, ci, draw_weights, grouped, load
from predict import domain, layout
from completed import validate_cost


METHODS = ("dflash", "schema")
BASES = (*METHODS, "ridge", "global", "cell")
POLICIES = (*BASES, "calibrated")
VERSIONS = ("zero", "measured")


def divide_up(cost_x_n: int, total: int) -> int | None:
    """The numerator already includes the number of evaluation attempts."""
    check(cost_x_n > 0, "empty calibration")
    if total <= 0:
        return None
    return (cost_x_n + total - 1) // total


def choice(sums):
    return METHODS[sums["schema"] < sums["dflash"]]


def choice_label(v):
    return "S" if v else "D"


def quality(base, alternative, cases):
    n = len(base)
    compared = list(zip(base, alternative, strict=True))
    check(
        all(
            (left["model"], left["id"], left["rep"]) == (r["model"], r["id"], r["rep"])
            for left, r in compared
        ),
        "quality alignment",
    )
    a, b = (
        {i for i, r in enumerate(base) if r["strict"]},
        {i for i, r in enumerate(alternative) if r["strict"]},
    )
    both = [(left, r) for left, r in compared if left["action"] and r["action"]]
    same = sum(left["action"] == r["action"] for left, r in both)
    result = dict(
        base_strict=len(a),
        calibrated_strict=len(b),
        lost=len(a - b),
        gained=len(b - a),
        groups_lost=len({cases[base[i]["id"]].group for i in a - b}),
        groups_gained=len({cases[base[i]["id"]].group for i in b - a}),
        same_ids=sum(left["ids_sha"] == r["ids_sha"] for left, r in compared),
        same_text=sum(left["text_sha"] == r["text_sha"] for left, r in compared),
        both_parsed=len(both),
        same_action=same,
        different_action=len(both) - same,
        one_parsed=sum(
            bool(left["action"]) != bool(r["action"]) for left, r in compared
        ),
        neither_parsed=sum(
            not left["action"] and not r["action"] for left, r in compared
        ),
        base_missing_eos=sum(not r["done"] for r in base),
        calibrated_missing_eos=sum(not r["done"] for r in alternative),
    )
    check(
        result["neither_parsed"] + result["one_parsed"] + len(both) == n,
        "parsed partition",
    )
    return result


def compare(base, calibrated, weighted_calibration, n):
    """Integer arithmetic for the ceiling. weighted_calibration = sum_f(C_f * n_f)."""
    check(base > 0 and calibrated > 0 and n > 0, "bad total")
    delta = base - calibrated
    return dict(
        base_ns=base,
        calibrated_ns=calibrated,
        saved_ms=delta / (n * 1e6),
        throughput_pct=100 * delta / calibrated,
        break_even=divide_up(weighted_calibration, delta),
    )


def combine(selected_folds):
    sizes = [f["attempts"] for f in selected_folds]
    n = sum(sizes)
    cost_weighted = sum(
        f["cost_ns"] * k for f, k in zip(selected_folds, sizes, strict=True)
    )
    result = dict(
        questions=n // 2,
        attempts=n,
        cost_ns=cost_weighted / n,
        schema_questions=sum(f["schema_questions"] for f in selected_folds),
        ridge_schema_questions=sum(f["ridge_schema_questions"] for f in selected_folds),
    )
    for v in VERSIONS:
        result[v] = {}
        for base in BASES:
            times = [f[v][base] for f in selected_folds]
            result[v][base] = compare(
                sum(t["base_ns"] for t in times),
                sum(t["calibrated_ns"] for t in times),
                cost_weighted,
                n,
            )
    fields = selected_folds[0]["quality"]
    # Group counts add because a component always belongs to a single fold.
    result["quality"] = {
        b: {
            field: sum(f["quality"][b][field] for f in selected_folds)
            for field in fields[b]
        }
        for b in fields
    }
    return result


def policy_times(bs, d, s, route, forecast, case, cost, uniform, local):
    """The only extra hint on a routing path is the one discarded when D wins."""
    hint_ns = s["ready_ns"] - s["prepare_ns"]
    check(0 <= hint_ns <= s["ns"], "negative or unbounded hint time")
    rows_by_name = dict(dflash=d, schema=s, ridge=forecast, calibrated=case)
    rows_by_name.update({"global": rows_by_name[uniform], "cell": rows_by_name[local]})
    zero = [rows_by_name[k]["ns"] for k in POLICIES]
    measured = list(zero)
    measured[POLICIES.index("ridge")] += cost["ridge"] + (0 if route else hint_ns)
    measured[-1] += cost["calibrated"]
    for k in rows_by_name:
        bs[k].append(rows_by_name[k])
    return zero, measured


def fold_summary(
    f, train, chosen, calibration, m, s, cases, ids, table, route, cost, uniform, local
):
    rows_by_name = {k: [] for k in ("ar", *POLICIES)}
    choices, price = chosen
    addresses = [(u, r) for u in ids for r in range(2)]
    n = len(addresses)
    totals = []
    for u, r in addresses:
        rows_by_name["ar"].append(table[m, s, "ar"][u, r])
        d = table[m, s, "dflash"][u, r]
        a = table[m, s, "schema"][u, r]
        forecast = route[m, u]
        row_times = policy_times(
            rows_by_name,
            d,
            a,
            forecast,
            a if forecast else d,
            a if choices else d,
            cost,
            uniform,
            local,
        )
        totals.append(row_times)
    sums = np.asarray(totals, dtype=np.int64).sum(axis=0).tolist()
    per_method = {
        method: sum(train[m, u, r, method] for u in calibration for r in (0, 1))
        for method in METHODS
    }
    check(
        price == sum(per_method.values()) and choice(per_method) == METHODS[choices],
        "pilot",
    )
    output = dict(
        fold=f,
        choice=METHODS[choices],
        calibration_ns=per_method,
        cost_ns=price,
        questions=n // 2,
        attempts=n,
        schema_questions=n // 2 if choices else 0,
        ridge_schema_questions=sum(route[m, u] for u in ids),
    )
    for v, measure in zip(VERSIONS, sums, strict=True):
        output[v] = {
            b: compare(x, measure[-1], price * n, n)
            for b, x in zip(BASES, measure[:-1], strict=True)
        }
    output["quality"] = {
        k: quality(rows_by_name[k], rows_by_name["calibrated"], cases)
        for k in ("ar", *BASES)
    }
    return output, list(zip(addresses, totals, strict=True))


def variability(h):
    lo, mid, hi = np.quantile(h, [0.05, 0.5, 0.95], method="linear")
    return {"p05": float(lo), "p50": float(mid), "p95": float(hi)}


def sensitivity(picks, folds, totals, cost):
    main = [f["choice"] == "schema" for f in folds]
    signals = ["".join(map(choice_label, decision)) for decision in picks]
    check(len(signals) == REPEATS and all(len(z) == 4 for z in signals), "sensitivity")
    n = totals["attempts"]
    result = dict(
        choices=signals,
        n=REPEATS,
        schema_decisions=sum(x.count("S") for x in signals),
        per_fold_schema=[sum(z[i] == "S" for z in signals) for i in range(4)],
        equal_to_main=sum(
            sum(a == b for a, b in zip(x, main, strict=True)) for x in picks
        ),
        same_four=sum(x == main for x in picks),
        schema_questions=variability(
            [
                sum(f["questions"] for f, take in zip(folds, x, strict=True) if take)
                for x in picks
            ]
        ),
    )
    for v in VERSIONS:
        result[v] = {}
        ns = [
            sum(
                f["zero"][METHODS[take]]["base_ns"]
                for f, take in zip(folds, x, strict=True)
            )
            + (n * cost["calibrated"] if v == "measured" else 0)
            for x in picks
        ]
        for b in BASES:
            base = totals[v][b]["base_ns"]
            saved = [base - r for r in ns]
            result[v][b] = dict(
                positive=sum(x > 0 for x in saved),
                negative=sum(x < 0 for x in saved),
                tied=sum(x == 0 for x in saved),
                ms=variability([x / n / 1e6 for x in saved]),
                throughput_pct=variability(
                    [100 * x / t for x, t in zip(saved, ns, strict=True)]
                ),
            )
    return result


def uncertainty(totals, records, cases, labels, weights):
    idx = [labels[cases[uid].group] for (uid, _), _ in records]
    times = np.asarray([x for _, x in records], dtype=np.int64)
    check(times.shape == (totals["attempts"], len(VERSIONS), len(POLICIES)), "shape")
    values = np.column_stack((times[:, 0, :], times[:, 1, :]))
    point, draws = grouped(values, idx, weights)
    check(
        len(draws) == DRAWS and len(set(idx)) == weights.shape[1],
        "missing bootstrap groups",
    )
    for i, v in enumerate(VERSIONS):
        ind = i * len(POLICIES)
        target = ind + len(BASES)
        for j, b in enumerate(BASES):
            k = ind + j
            item = totals[v][b]
            check(
                abs((point[k] - point[target]) / 1e6 - item["saved_ms"]) < 1e-8,
                "mean agreement",
            )
            item["saving_interval"] = ci(
                item["saved_ms"], (draws[:, k] - draws[:, target]) / 1e6
            )
            item["rate_interval"] = ci(
                item["throughput_pct"], 100 * (draws[:, k] / draws[:, target] - 1)
            )


def evaluate(
    model, suite, table, cases, design, train, route, cost, uniform, labels, weights
):
    groups = [
        sorted(i for i, t in cases.items() if t.suite == suite and t.fold == f)
        for f in range(4)
    ]
    sums = {k: sum(r["ns"] for r in table[model, suite, k].values()) for k in METHODS}
    local = choice(sums)
    decisions = [
        [choose(train, model, block) for block in part] for part in design[suite]
    ]
    folds = []
    records = []
    for f, ids in enumerate(groups):
        check(
            {cases[i].fold for i in design[suite][f][0]}.isdisjoint({f}),
            "calibration overlap",
        )
        out, raw = fold_summary(
            f,
            train,
            decisions[f][0],
            design[suite][f][0],
            model,
            suite,
            cases,
            ids,
            table,
            route,
            cost,
            uniform,
            local,
        )
        folds.append(out)
        records.extend(raw)
    pooled = combine(folds)
    for k in METHODS:
        check(sums[k] == pooled["measured"][k]["base_ns"], "broken fold aggregation")
    uncertainty(pooled, records, cases, labels, weights)
    picks = [[decisions[f][j][0] for f in range(4)] for j in range(1, REPEATS + 1)]
    return dict(
        static=local,
        folds=folds,
        all=pooled,
        sensitivity=sensitivity(picks, folds, pooled, cost),
    )


def selection(data):
    return choice(
        {
            k: sum(
                r["ns"]
                for (_, _, method), v in data.items()
                if method == k
                for r in v.values()
            )
            for k in METHODS
        }
    )


def load_checked(source, forecasts, slip, preview):
    record = read(slip)
    validate_cost(source, forecasts, record, preview)
    check(
        record["inputs"] == sha(source)
        and record["n"] == 7952
        and record["loops"] == 50,
        "selection input",
    )
    checks = describe(record["loop_ns"], 7952)
    for k, item in checks.items():
        for metric, value in item.items():
            check(
                math.isclose(
                    record["mean_per_loop_ns"][k][metric], value, rel_tol=1e-13
                ),
                "cost summary",
                metric,
            )
    return record, {k: v["ns"] for k, v in checks.items()}


def analyze(source, forecasts, slip, preview):
    record, cost = load_checked(source, forecasts, slip, preview)
    groups = plans()
    cases = layout()
    table = load(rows(source), cases)
    fit = {}
    for line in rows(forecasts):
        m, uid = line["model"], line["id"]
        case = cases[uid]
        check(
            (line["suite"], line["group"], line["fold"])
            == (case.suite, case.group, case.fold)
            and m in MODELS
            and (m, uid) not in fit,
            "forecast alignment",
        )
        fit[m, uid] = line["y_hat"]["ridge"] > 0
    check(
        len(fit) == 7952
        and len(table) == 256
        and sum(map(len, table.values())) == 63616,
        "table coverage",
    )
    train = {
        (m, u, i, k): r["ns"]
        for (m, _, k), v in table.items()
        if k in METHODS
        for (u, i), r in v.items()
    }
    check(len(train) == 31808, "pair coverage")
    uniform = selection(table)
    results = {m: {} for m in MODELS}
    seen = set()
    for area, seed in SEEDS.items():
        labels = {
            g: i
            for i, g in enumerate(
                sorted(
                    {
                        case.group
                        for case in cases.values()
                        if domain(case.suite) == area
                    }
                )
            )
        }
        weights = draw_weights(labels, seed)
        for m in MODELS:
            for s in SUITES:
                if domain(s) != area:
                    continue
                results[m][s] = evaluate(
                    m,
                    s,
                    table,
                    cases,
                    groups,
                    train,
                    fit,
                    cost,
                    uniform,
                    labels,
                    weights,
                )
                seen.add((m, s))
    check(len(seen) == 64, "not all deployments")
    selected_count = {
        k: sum(results[m][s]["all"][field] for m, s in seen)
        for k, field in (
            ("ridge", "ridge_schema_questions"),
            ("calibrated", "schema_questions"),
        )
    }
    check(record["positive"] == selected_count, "CPU benchmark decisions")
    pooled = {}
    for v in VERSIONS:
        totals = {
            k: sum(results[m][s]["all"][v][k]["base_ns"] for m, s in seen)
            for k in BASES
        }
        total_c = sum(
            results[m][s]["all"][v]["dflash"]["calibrated_ns"] for m, s in seen
        )
        check(
            totals["cell"] <= totals["global"] == min(totals[k] for k in METHODS),
            "oracle ordering",
        )
        pooled[v] = dict(
            ns={**totals, "calibrated": total_c},
            relative_to_calibrated_pct={
                k: 100 * (t / total_c - 1) for k, t in totals.items()
            },
        )
    return dict(
        source=sha(source),
        forecast=sha(forecasts),
        plan=sha(PLAN),
        cost=sha(slip),
        preview=preview,
        cost_ns=cost,
        uniform=uniform,
        positive=selected_count,
        draws=DRAWS,
        seeds=SEEDS,
        pooled=pooled,
        models=results,
    )


def export(result, destination):
    destination.mkdir(parents=True, exist_ok=False)
    write(destination / "calibration.json", result)
    records = []
    for m, cells in result["models"].items():
        for s, cell in cells.items():
            choices = "".join(
                choice_label(f["choice"] == "schema") for f in cell["folds"]
            )
            a = cell["all"]
            for v in VERSIONS:
                for b in BASES:
                    q = a["quality"][b]
                    r = a[v][b]
                    sens = cell["sensitivity"][v][b]
                    records.append(
                        dict(
                            model=m,
                            suite=s,
                            static_best=cell["static"],
                            global_best=result["uniform"],
                            selection_cost=v,
                            base=b,
                            folds=choices,
                            pairs=a["attempts"],
                            pilot_ms=a["cost_ns"] / 1e6,
                            base_ms=r["base_ns"] / a["attempts"] / 1e6,
                            local_ms=r["calibrated_ns"] / a["attempts"] / 1e6,
                            saved_ms=r["saved_ms"],
                            lo=r["saving_interval"]["low"],
                            hi=r["saving_interval"]["high"],
                            rate_pct=r["throughput_pct"],
                            rate_lo=r["rate_interval"]["low"],
                            rate_hi=r["rate_interval"]["high"],
                            break_even=r["break_even"],
                            positive_lists=sens["positive"],
                            sensitivity_p05=sens["ms"]["p05"],
                            sensitivity_p95=sens["ms"]["p95"],
                            **q,
                        )
                    )
    check(len(records) == 640, "export count")
    with (destination / "calibration.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--rows", type=Path, required=True, help="Completed replay table"
    )
    parser.add_argument(
        "--predictions", type=Path, default=ROOT / "output/prediction/predictions.jsonl"
    )
    parser.add_argument("--cost", type=Path, default=ROOT / "prep/choice-cost.json")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    result = analyze(args.rows, args.predictions, args.cost, args.preview)
    export(result, args.out)
    print(
        "Verified calibration for 64 cells and 256 splits. Synthetic:",
        result["preview"],
    )
