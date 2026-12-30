"""Fixed secondary evaluation of choices based on eight earlier DFlash logs.

Evaluate the two wholly new families only. Never use test outcomes to choose
a policy. Group resampling conditions on decisions, including the auxiliary
latency policies. Startup costs are evaluated separately from latency.
"""

from __future__ import annotations

from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
import csv
import math

import numpy as np

from assets import ROOT, SUITES, check, rows, read, sha, write
from calibrate import quality, divide_up, variability
from history_inputs import baseline, bindings, export_checks
from cases import digest
from choice_cost import plans, paired_durations
from effects import grouped, load
from history_cost import (
    MODELS,
    SELECTORS,
    PROTOCOL,
    integrity,
    sample_logs,
    isolate,
    decision_pin,
    pilot_durations,
    records,
    describe,
    REPEATS,
)
from predict import CHECKS, DOMAINS, DRAWS, FAMILIES, SEED, domain, layout

CHECKS_AC = ("A", "C")
METHODS = ("dflash", "schema")
BASES = (*METHODS, "length", "timed8", "timed32", "ridge")
TIMINGS = ("zero", "measured")
POLICIES = (*BASES, "history")
SCENARIOS = ("archived", "fresh")
HORIZONS = (100, 1000, 10000)
MS = 1_000_000


def ratio(a, b):
    return a / b if b else None


def evaluation_weights(cases, draws=DRAWS):
    """Use exactly the grouped resamples from the forecast study."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    for key in DOMAINS:
        groups = sorted({c.group for c in cases.values() if domain(c.suite) == key})
        n = len(groups)
        weights = np.empty((draws, n), dtype=np.float64)
        for start in range(0, draws, 512):
            k = min(512, draws - start)
            chosen = rng.integers(0, n, (k, n), dtype=np.int64)
            weights[start : start + k] = np.bincount(
                (chosen + n * np.arange(k)[:, None]).ravel(), minlength=k * n
            ).reshape(k, n)
        yield key, {g: i for i, g in enumerate(groups)}, weights


def cell_weight(m, s):
    (key,) = [k for k in CHECKS_AC if s in CHECKS[k][1]]
    families, suites = CHECKS[key]
    (family,) = [f for f in families if m in FAMILIES[f]]
    return key, 1 / (len(families) * len(FAMILIES[family]) * len(suites))


def accepted_gain(d, s):
    if d["first"] != "dflash" or not d["agree"] or s["first"] != "schema":
        return None
    return s["accepted"] - d["accepted"]


def diagnostics(audit):
    def error(values):
        exact = sum(x == 0 for _, x in values)
        absolute = sum(x for _, x in values)
        return dict(
            n=len(values),
            exact=exact,
            exact_rate=ratio(exact, len(values)),
            absolute=absolute,
            mae=ratio(absolute, len(values)),
        )

    data = [(same, delta) for _, _, same, delta in audit if delta is not None]
    check(all(x == 0 for same, x in data if same), "mismatch on identical sequences")
    return dict(
        n=len(audit),
        predicted=sum(x[0] for x in audit),
        applied=sum(x[1] for x in audit),
        applicability_mismatch=sum(a != b for a, b, _, _ in audit),
        same_ids=sum(x[2] for x in audit),
        both=error(data),
        same=error([x for x in data if x[0]]),
        different=error([x for x in data if not x[0]]),
    )


def diagnose(uid, r, m, s, table, histories):
    obs = histories[m, uid, r]
    d = table[m, s, "dflash"][uid, r]
    p = table[m, s, "schema"][uid, r]
    check(
        obs.accepted == d["accepted"]
        and obs.eligible == (d["first"] == "dflash" and d["agree"])
        and len(obs.proposal) == p["prefix_len"],
        "invalid D history",
        m,
        uid,
    )
    actual = accepted_gain(d, p)
    return (
        obs.eligible,
        p["first"] == "schema",
        d["ids_sha"] == p["ids_sha"],
        (abs(obs.matches() - p["accepted"]) if actual is not None else None),
    )


def selections(m, s, f, design, decisions, table, times):
    """The last column is a diagnostic using S, never a policy input."""
    result = []
    for i, sample in enumerate(design[s][f]):
        record = decisions[m, s, f, i]
        take = {name: record[name] for name in ("history", "length")}
        for name in ("timed8", "timed32"):
            d, p = pilot_durations(times, m, sample, name == "timed32")
            take[name] = sum(d) > sum(p)
        actual = [
            accepted_gain(table[m, s, "dflash"][u, 0], table[m, s, "schema"][u, 0])
            for u in sample
        ]
        present = [x for x in actual if x is not None]
        take["observed"] = bool(present) and sum(present) >= 0
        check(not take["history"] or take["length"], "nested choices")
        result.append(take)
    return result


def one_time(m, s, sample, table, times, setup):
    """One deployment, computed after choices. Integer ns to preserve ceilings."""
    hints = sum(
        table[m, s, "schema"][u, 0]["ready_ns"]
        - table[m, s, "schema"][u, 0]["prepare_ns"]
        for u in sample
    )
    plain = sum(times[m, u, 0, "dflash"] for u in sample)
    check(hints >= 0 and plain > 0, "invalid pilot times")
    out = {}
    for scenario in SCENARIOS:
        costs = dict.fromkeys(POLICIES, 0)
        for j in ("history", "length"):
            costs[j] = hints + setup[j] + (plain if scenario == "fresh" else 0)
        for j in ("timed8", "timed32"):
            costs[j] = (
                sum(map(sum, pilot_durations(times, m, sample, j == "timed32")))
                + setup[j]
            )
        out[scenario] = costs
    return dict(hints_ns=hints, dflash_ns=plain, cost_ns=out)


def payback(costs, sizes, totals):
    """Both the policy and the comparator may have nonzero startup cost."""
    n = sum(sizes)
    result = {}
    for scenario in SCENARIOS:
        weighted = {
            k: sum(
                count * fee[scenario][k]
                for count, fee in zip(sizes, costs, strict=True)
            )
            for k in POLICIES
        }
        gap = {k: totals[k] - totals["history"] for k in BASES}
        check(all(weighted[k] == 0 for k in METHODS), "unexpected constant setup")
        result[scenario] = dict(
            setup_ms={k: v / (MS * n) for k, v in weighted.items()},
            break_even={k: divide_up(weighted["history"], gap[k]) for k in METHODS},
            saved_total_ms={
                str(horizon): {
                    k: (weighted[k] - weighted["history"] + horizon * gap[k]) / (MS * n)
                    for k in BASES
                }
                for horizon in HORIZONS
            },
        )
    return result


def per_request(timing, route, rows_by_method, lookup_ns):
    """Report integer nanoseconds for the selected and counterfactual paths."""
    out = [rows_by_method[k]["ns"] for k in POLICIES]
    if timing == "measured":
        for k in SELECTORS:
            out[POLICIES.index(k)] += lookup_ns["calibrated"]
        s = rows_by_method["schema"]
        out[POLICIES.index("ridge")] += lookup_ns["ridge"] + (
            0 if route else s["ready_ns"] - s["prepare_ns"]
        )
    return out


def contrasts(matrix):
    """Mean difference and normalized reduction against each baseline."""
    base, selected = matrix[..., :-1], matrix[..., [-1]]
    check(np.all(base > 0) and np.all(selected > 0), "positive times")
    return np.stack(((base - selected) / MS, 100 * (base - selected) / base), axis=-1)


def quantiles(data):
    check(
        np.all(np.isfinite(data)) and data.ndim == 4 and len(data) > 1, "invalid draws"
    )
    points, samples = data[0], data[1:]
    band = np.quantile(samples, [0.025, 0.05, 0.975], axis=0, method="linear")
    out = {}
    for i, t in enumerate(TIMINGS):
        out[t] = {}
        for j, k in enumerate(BASES):
            out[t][k] = {}
            for col, field in enumerate(("ms", "latency_pct")):
                lo, lower, hi = band[:, i, j, col].tolist()
                out[t][k][field] = dict(
                    estimate=float(points[i, j, col]), low=lo, lower95=lower, high=hi
                )
    return out


def conditional(times, idx, weights):
    n = len(times)
    values = np.asarray(times, dtype=np.int64)
    check(values.shape == (n, len(TIMINGS), len(POLICIES)), "request timing array")
    point, draws = grouped(values.reshape(n, -1), idx, weights)
    check(len(draws) == len(weights), "a group was lost")
    series = np.vstack((point, draws)).reshape(-1, len(TIMINGS), len(POLICIES))
    return contrasts(series)


def sensitivity(folds, totals, lookup_ns):
    """Enumerate all auxiliary lists. No optimization over their outcomes."""
    n = sum(f["attempts"] for f in folds)
    main = [f["choices"][0] for f in folds]
    all_lists = [tuple(f["choices"][i] for f in folds) for i in range(1, 101)]
    selectors = (*SELECTORS, "observed")
    encoded = {
        k: ["".join("S" if d[k] else "D" for d in sample) for sample in all_lists]
        for k in selectors
    }
    stats = {
        k: dict(
            chose_s=sum(r.count("S") for r in encoded[k]),
            stable=sum(
                sum(a[k] == b[k] for a, b in zip(main, sample, strict=True))
                for sample in all_lists
            ),
            different_from_history=sum(
                sum(a[k] != a["history"] for a in sample) for sample in all_lists
            ),
        )
        for k in selectors
    }
    table = []
    for sample in all_lists:
        costs = {}
        for k in POLICIES:
            if k in SELECTORS:
                cost = sum(
                    f["totals_ns"]["zero"][METHODS[d[k]]]
                    for f, d in zip(folds, sample, strict=True)
                )
                costs[k] = (cost, cost + lookup_ns["calibrated"] * n)
            else:
                costs[k] = tuple(totals[t][k] for t in TIMINGS)
        table.append([[costs[k][i] for k in POLICIES] for i in range(len(TIMINGS))])
    contrast = contrasts(np.asarray(table, dtype=np.int64) / n)
    return dict(
        choices=encoded, counts=stats, effects=sensitivity_stats(contrast)
    ), contrast


def sensitivity_stats(data):
    return {
        timing: {
            base: dict(
                ms=variability(data[:, i, j, 0].tolist()),
                latency_pct=variability(data[:, i, j, 1].tolist()),
                positive=int((data[:, i, j, 0] > 0).sum()),
                zero=int((data[:, i, j, 0] == 0).sum()),
                negative=int((data[:, i, j, 0] < 0).sum()),
            )
            for j, base in enumerate(BASES)
        }
        for i, timing in enumerate(TIMINGS)
    }


def aggregate_times(measures):
    values = np.asarray(measures, dtype=np.int64)
    check(values.shape[1:] == (2, len(POLICIES)), "method grid")
    return {
        v: dict(zip(POLICIES, arr, strict=True))
        for v, arr in zip(TIMINGS, values.sum(axis=0).tolist(), strict=True)
    }


def cell(
    m,
    s,
    cases,
    design,
    decisions,
    logs,
    times,
    table,
    fit,
    lookup_ns,
    setup,
    labels,
    weights,
    previous,
):
    selected = {k: [] for k in ("ar", *POLICIES)}
    groups = []
    events = []
    all_times = []
    folds = []
    for f in range(4):
        ids = sorted(u for u, c in cases.items() if c.suite == s and c.fold == f)
        choices = selections(m, s, f, design, decisions, table, times)
        pick = choices[0]
        pilot = design[s][f][0]
        check(len(choices) == 101 and set(ids).isdisjoint(pilot), "overlap")
        startup = one_time(m, s, pilot, table, times, setup)
        begin = len(all_times)
        for uid in ids:
            route = fit[m, uid]
            for r in (0, 1):
                groups.append(labels[cases[uid].group])
                events.append(diagnose(uid, r, m, s, table, logs))
                sources = {k: table[m, s, k][uid, r] for k in ("ar", *METHODS)}
                sources.update({k: sources[METHODS[pick[k]]] for k in SELECTORS})
                sources["ridge"] = sources[METHODS[route]]
                for k, row in sources.items():
                    selected[k].append(row)
                all_times.append(
                    [per_request(t, route, sources, lookup_ns) for t in TIMINGS]
                )
        sub = all_times[begin:]
        fold_times = aggregate_times(sub)
        check(len(sub) == 2 * len(ids), "wrong fold count")
        old = previous["folds"][f]
        check(
            old["choice"] == METHODS[pick["timed32"]]
            and old["attempts"] == len(sub)
            and old["cost_ns"] + setup["timed32"]
            == startup["cost_ns"]["archived"]["timed32"],
            "time calibration choices",
        )
        for t in TIMINGS:
            check(
                all(
                    old[t][b]["base_ns"] == fold_times[t][b]
                    for b in (*METHODS, "ridge")
                )
                and old[t]["ridge"]["calibrated_ns"] == fold_times[t]["timed32"],
                "time calibration totals",
            )
        folds.append(
            dict(
                fold=f,
                attempts=len(sub),
                choices=choices,
                log_summary=decisions[m, s, f, 0],
                observed_diff=pick["observed"] != pick["history"],
                totals_ns=fold_times,
                **startup,
            )
        )
    totals = aggregate_times(all_times)
    curve = conditional(all_times, groups, weights)
    alternative, other = sensitivity(folds, totals, lookup_ns)
    check(
        alternative["choices"]["timed32"] == previous["sensitivity"]["choices"],
        "32-run sensitivity",
    )
    outcomes = {
        b: quality(selected[b], selected["history"], cases) for b in ("ar", *BASES)
    }
    shifts = {
        k: sum(f["choices"][0][k] != f["choices"][0]["history"] for f in folds)
        for k in ("observed", "length", "timed8", "timed32")
    }
    decisions_summary = {
        k: "".join("S" if f["choices"][0][k] else "D" for f in folds)
        for k in (*SELECTORS, "observed")
    }
    for f in folds:
        f["choice"] = f.pop("choices")[0]
    deployment = payback(
        [f["cost_ns"] for f in folds],
        [f["attempts"] for f in folds],
        totals["measured"],
    )
    return (
        dict(
            attempts=len(all_times),
            questions=len(all_times) // 2,
            folds=folds,
            choices=decisions_summary,
            totals_ns=totals,
            choices_changed=shifts,
            effects=quantiles(curve),
            setup=deployment,
            quality=outcomes,
            reconstruction=diagnostics(events),
            sensitivity=alternative,
        ),
        curve,
        other,
        events,
    )


def check_decision(stats):
    return all(
        stats[a]["effects"]["measured"][b]["ms"]["lower95"] > 0
        for a in CHECKS_AC
        for b in METHODS
    )


def summarize(cells):
    """Counts are raw, not family-weighted. All model-request pairs count separately."""
    quality_counts = {
        b: {
            k: sum(cell["quality"][b][k] for cell in cells)
            for k in cells[0]["quality"][b]
        }
        for b in ("ar", *BASES)
    }
    for q in quality_counts.values():
        check(
            q["base_strict"] - q["lost"] + q["gained"] == q["calibrated_strict"],
            "credit identity",
        )
    return dict(
        cells=len(cells),
        questions=sum(x["questions"] for x in cells),
        attempts=sum(x["attempts"] for x in cells),
        quality=quality_counts,
        trials=len(cells) * 4,
        chose_s={
            k: sum(x["choices"][k].count("S") for x in cells)
            for k in (*SELECTORS, "observed")
        },
        changed={
            k: sum(x["choices_changed"][k] for x in cells)
            for k in ("observed", "length", "timed8", "timed32")
        },
        sensitivity={
            k: {
                j: sum(x["sensitivity"]["counts"][k][j] for x in cells)
                for j in ("chose_s", "stable", "different_from_history")
            }
            for k in (*SELECTORS, "observed")
        },
    )


def analyze(
    cases,
    design,
    decisions,
    logs,
    times,
    table,
    fit,
    lookup_ns,
    setup,
    previous,
    draws=DRAWS,
):
    cells = {m: {} for m in MODELS}
    pooled = {
        key: dict(
            weight=0.0,
            data=[],
            events=[],
            main=np.zeros((draws + 1, 2, len(BASES), 2)),
            other=np.zeros((100, 2, len(BASES), 2)),
        )
        for key in CHECKS_AC
    }
    for source, labels, weights in evaluation_weights(cases, draws):
        for s in SUITES:
            if domain(s) != source:
                continue
            for m in MODELS:
                arm, w = cell_weight(m, s)
                result, curve, extra, events = cell(
                    m,
                    s,
                    cases,
                    design,
                    decisions,
                    logs,
                    times,
                    table,
                    fit,
                    lookup_ns,
                    setup,
                    labels,
                    weights,
                    previous[m][s],
                )
                cells[m][s] = result
                pool = pooled[arm]
                pool["weight"] += w
                pool["data"].append(result)
                pool["events"].extend(events)
                pool["main"] += w * curve
                pool["other"] += w * extra

    checks = {}
    for key, pool in pooled.items():
        check(
            math.isclose(pool["weight"], 1) and len(pool["data"]) == 12,
            "holdout weights",
        )
        checks[key] = dict(
            effects=quantiles(pool["main"]),
            sensitivity=sensitivity_stats(pool["other"]),
            counts=summarize(pool["data"]),
            reconstruction=diagnostics(pool["events"]),
        )
        check(
            checks[key]["counts"]["questions"] == {"A": 2406, "C": 576}[key],
            "holdout sizes",
        )

    totals = summarize([c for models in cells.values() for c in models.values()])
    totals["reconstruction"] = diagnostics(
        [x for pool in pooled.values() for x in pool["events"]]
    )
    check(totals["attempts"] == 5964 and totals["trials"] == 96, "holdout coverage")
    return dict(
        checks=checks,
        history_supported=check_decision(checks),
        totals=totals,
        draws=draws,
        seed=SEED,
        models=cells,
    )


def forecasts(source, cases):
    fit = {}
    for row in rows(source):
        m, uid = row["model"], row["id"]
        if m not in MODELS:
            continue
        case = cases[uid]
        check(
            (case.fold, case.group, case.suite)
            == (row["fold"], row["group"], row["suite"])
            and (m, uid) not in fit,
            "forecast layout",
        )
        fit[m, uid] = row["y_hat"]["ridge"] > 0
    check(len(fit) == 2982, "forecast coverage")
    return fit


def verify_setup(test, source, token, blocks, expected, previous_cost):
    check(
        test["hardware"] == previous_cost["hardware"]
        and test["decoder"] == "none"
        and test["n"] == 96
        and test["loops"] == REPEATS
        and test["selector"] == sha(ROOT / "code/history_policy.py")
        and test["measurement"] == sha(ROOT / "code/history_cost.py")
        and test["protocol"] == sha(PROTOCOL)
        and test["source"] == sha(source)
        and test["choices"] == token
        and test["blocks"] == blocks
        and test["decisions"] == digest(expected)
        and datetime.fromisoformat(previous_cost["last"])
        < datetime.fromisoformat(test["first"])
        < datetime.fromisoformat(test["last"]),
        "unverified setup price",
    )
    estimated = describe(test["loop_ns"])
    check(estimated == test["setup_ns"], "setup summary")
    return {k: v["ns"] for k, v in estimated.items()}


def run(raw, source, predictions, cost, setup_cost, calibration, *, preview=False):
    check(raw.resolve() == (ROOT / "raw").resolve(), "use this run's accepted blocks")
    pin, guard = integrity()
    logs, blocks = sample_logs(raw, pin, guard, artificial=preview)
    design, cases = plans(), layout()
    decisions = isolate(logs, design, cases)
    token = decision_pin(decisions)
    times = paired_durations(source, cases)
    _, expected = records(logs, decisions, design, times)
    old_cost, lookup_ns, prior, links = baseline(
        source, predictions, cost, calibration, preview
    )
    setup_hash = sha(setup_cost)
    receipt = read(setup_cost)
    check(receipt["baseline"] == links, "setup used a different calibration")
    setup = verify_setup(receipt, source, token, blocks, expected, old_cost)
    table = load(rows(source), cases)
    fit = forecasts(predictions, cases)
    result = analyze(
        cases,
        design,
        decisions,
        logs,
        times,
        table,
        fit,
        lookup_ns,
        setup,
        prior["models"],
    )
    check(
        (pin, guard) == integrity()
        and decision_pin(decisions) == token
        and links == bindings(source, predictions, cost, calibration)
        and setup_hash == sha(setup_cost),
        "changed history plan",
    )
    return dict(
        source=sha(source),
        forecast=sha(predictions),
        blocks=blocks,
        protocol=sha(PROTOCOL),
        calibration=sha(calibration),
        cost=sha(cost),
        setup=setup_hash,
        preview=preview,
        choices=token,
        setup_ns=setup,
        lookup_ns=lookup_ns,
        **result,
    )


def export(result, dest):
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "history.json", result)
    records = []
    for m, models in result["models"].items():
        for s, cell in models.items():
            key, _ = cell_weight(m, s)
            hist = cell["totals_ns"]["measured"]["history"]
            for b in BASES:
                cmp = cell["effects"]["measured"][b]["ms"]
                q = cell["quality"][b]
                budgets = {}
                for name in SCENARIOS:
                    funds = cell["setup"][name]
                    budgets[name + "_ms"] = funds["setup_ms"]["history"]
                    budgets[name + "_break_even"] = funds["break_even"].get(b)
                    for n in HORIZONS:
                        budgets[name + "_saved_ms_" + str(n)] = funds["saved_total_ms"][
                            str(n)
                        ][b]
                records.append(
                    dict(
                        arm=key,
                        model=m,
                        suite=s,
                        base=b,
                        attempts=cell["attempts"],
                        history=cell["choices"]["history"],
                        length=cell["choices"]["length"],
                        timed8=cell["choices"]["timed8"],
                        timed32=cell["choices"]["timed32"],
                        selected_ms=hist / (cell["attempts"] * MS),
                        saved_ms=cmp["estimate"],
                        lo=cmp["low"],
                        hi=cmp["high"],
                        positive_lists=cell["sensitivity"]["effects"]["measured"][b][
                            "positive"
                        ],
                        lost=q["lost"],
                        gained=q["gained"],
                        same_ids=q["same_ids"],
                        changed_action=q["different_action"],
                        **budgets,
                    )
                )
    check(len(records) == 144, "incomplete export")
    with (dest / "history.csv").open("x", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(records)
    export_checks(result, dest, CHECKS_AC, METHODS)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--raw", type=Path, default=ROOT / "raw")
    p.add_argument("--rows", type=Path, required=True, help="Completed replay table")
    p.add_argument(
        "--predictions", type=Path, default=ROOT / "output/prediction/predictions.jsonl"
    )
    p.add_argument("--cost", type=Path, default=ROOT / "prep/choice-cost.json")
    p.add_argument("--setup-cost", type=Path, default=ROOT / "prep/history-cost.json")
    p.add_argument(
        "--calibration", type=Path, default=ROOT / "output/calibration/calibration.json"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--preview", action="store_true", help="Accept marked synthetic inputs only"
    )
    args = p.parse_args()
    check(
        not args.out.exists() and not args.out.is_symlink(), "choose a new destination"
    )
    result = run(
        args.raw,
        args.rows,
        args.predictions,
        args.cost,
        args.setup_cost,
        args.calibration,
        preview=args.preview,
    )
    export(result, args.out)
    print(
        "Synthetic history" if args.preview else "History verified",
        result["totals"]["attempts"],
        result["history_supported"],
        sha(args.out / "history.json"),
    )
