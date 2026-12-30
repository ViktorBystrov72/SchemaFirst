"""Descriptive limits of a common prefill-free forecast across model sizes."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import fsum, isclose, log
from pathlib import Path
from statistics import median

import numpy as np

from assets import ROOT, SUITES, check, rows, sha, write
from effects import SEEDS, DRAWS, ci, draw_weights, grouped
from plan import methods
from predict import CHECKS, FAMILIES, domain, features, layout, times

SERIES = {f: ms for f, ms in FAMILIES.items() if len(ms) > 1}
POOLS = {
    name: (tuple(f for f in fs if f in SERIES), suites)
    for name, (fs, suites) in CHECKS.items()
}
POOLS["balanced"] = (tuple(SERIES), SUITES)


def close(x, y):
    check(isclose(x, y, abs_tol=1e-9, rel_tol=1e-10), "accounting identity", x, y)


def choose_fit(values):
    """A single or separate decision in hindsight. True selects S, ties use D."""
    separate = [v > 0 for v in values]
    pooled = [fsum(values) > 0] * len(values)
    return separate, pooled


def advantage(mask, values):
    return fsum(v for v, take in zip(values, mask, strict=True) if take) / len(values)


def evaluate(values, by_rep, suffix):
    separate, pooled = choose_fit(values)
    hindsight = advantage(separate, values) - advantage(pooled, values)
    close(hindsight, (fsum(map(abs, values)) - abs(fsum(values))) / (2 * len(values)))
    result = {
        "hindsight": hindsight,
        "hindsight_separate_vs_d": advantage(separate, values),
        "hindsight_common_vs_d": advantage(pooled, values),
    }
    comparisons = defaultdict(list)
    for r, train in enumerate(by_rep):
        test = by_rep[1 - r]
        individual, shared = choose_fit(train)
        ind = advantage(individual, test)
        common = advantage(shared, test)
        always_s = fsum(test) / len(test)
        loss = ind - common
        result[f"fit{r}_eval{1 - r}"] = loss
        comparisons["held_repeat"].append(loss)
        comparisons["held_separate_vs_d"].append(ind)
        comparisons["held_common_vs_d"].append(common)
        comparisons["held_separate_vs_s"].append(ind - always_s)
        comparisons["held_common_vs_s"].append(common - always_s)
    for k, vs in comparisons.items():
        result[k] = fsum(vs) / 2
    return {f"{k}_{suffix}": v for k, v in result.items()}


def vector(t, forecast):
    """Rows are sizes. Columns D0, D1, S0, S1 in integer nanoseconds."""
    n = len(t)
    check(n in (2, 3) and all(len(row) == 4 and min(row) > 0 for row in t), "sizes")
    d = [v[0] + v[1] for v in t]
    s = [v[2] + v[3] for v in t]
    y = [100 * log(a / b) for a, b in zip(d, s, strict=True)]
    middle = median(y)
    best = fsum(abs(x - middle) for x in y) / n
    mae = fsum(abs(x - 100 * forecast) for x in y) / n
    close(best, (max(y) - min(y)) / n)
    check(best <= mae + 1e-9, "lower bound")
    delta = [a - b for a, b in zip(d, s, strict=True)]
    repeats = [[v[r] - v[r + 2] for v in t] for r in (0, 1)]
    by_size = list(zip(*repeats, strict=True))
    opposite = min(delta) < 0 < max(delta)
    stable = any(min(x) > 0 for x in by_size) and any(max(x) < 0 for x in by_size)
    check(not stable or opposite, "inconsistent signs")
    ms = [x / 2e6 for x in delta]
    ms_rep = [[x / 1e6 for x in dx] for dx in repeats]
    pp = [100 * x / a for x, a in zip(delta, d, strict=True)]
    pp_rep = [
        [100 * x / a[r] for x, a in zip(dx, t, strict=True)]
        for r, dx in enumerate(repeats)
    ]
    return {
        "minimum_mae": best,
        "regression_mae": mae,
        "excess_mae": mae - best,
        "opposite_pct": 100 * int(opposite),
        "stable_opposite_pct": 100 * int(stable),
        "repeat_switch_pct": 100 * sum(a * b < 0 for a, b in by_size) / n,
        "repeat_ties_pct": 100 * sum(0 in pair for pair in by_size) / n,
        "pooled_ties_pct": 100 * sum(x == 0 for x in delta) / n,
        **evaluate(ms, ms_rep, "ms"),
        **evaluate(pp, pp_rep, "pp"),
    }


def common(family, uid, facts, forecasts, c):
    models = SERIES[family]
    first = facts[models[0], uid]
    forecast = forecasts[models[0], uid]
    for m in models:
        f = facts[m, uid]
        p = forecasts[m, uid]
        check(
            all(
                f[k] == first[k]
                for k in (
                    "prompt_sha",
                    "prompt_len",
                    "schema",
                    "prefix_len",
                    "block",
                    "suite",
                )
            ),
            "unequal inputs",
            family,
            uid,
        )
        check(
            all(f[k] == p[k] for k in ("prompt_len", "prefix_len", "block", "suite"))
            and p["fold"] == c.fold
            and p["group"] == c.group
            and p["y_hat"]["ridge"] == forecast["y_hat"]["ridge"],
            "unequal predictions",
            family,
            uid,
        )
    return forecast["y_hat"]["ridge"]


def estimates(names, point, draws):
    return {
        k: ci(v, draws[:, i]) for i, (k, v) in enumerate(zip(names, point, strict=True))
    }


def study(cases, facts, forecasts, measured, draws=DRAWS):
    cells = {f: {} for f in SERIES}
    pools = {}
    names = None
    for d, seed in SEEDS.items():
        groups = sorted({c.group for c in cases.values() if domain(c.suite) == d})
        ix = {g: k for k, g in enumerate(groups)}
        weights = draw_weights(groups, seed, draws)
        for suite in SUITES:
            if domain(suite) != d:
                continue
            ids = sorted(i for i, c in cases.items() if c.suite == suite)
            idx = np.array([ix[cases[i].group] for i in ids], dtype=np.int64)
            for f, ms in SERIES.items():
                observed = []
                for uid in ids:
                    pred = common(f, uid, facts, forecasts, cases[uid])
                    obs = vector([measured[m, uid] for m in ms], pred)
                    if names is None:
                        names = tuple(obs)
                    check(tuple(obs) == names, "metric order")
                    observed.append(obs)
                values = np.asarray([list(r.values()) for r in observed], dtype=float)
                point, sim = grouped(values, idx, weights)
                check(len(sim) == draws, "empty draws")
                examples = [
                    i
                    for i, r in zip(ids, observed, strict=True)
                    if r["stable_opposite_pct"]
                ]
                cells[f][suite] = dict(
                    sizes=list(ms),
                    n=len(ids),
                    opposite=sum(bool(r["opposite_pct"]) for r in observed),
                    stable=len(examples),
                    stable_ids=examples,
                    metrics=estimates(names, point, sim),
                )
                for key, (families, suites) in POOLS.items():
                    if f not in families or suite not in suites:
                        continue
                    if key not in pools:
                        pools[key] = [0, 0, np.zeros_like(point), np.zeros_like(sim)]
                    item = pools[key]
                    item[0] += 1
                    item[1] += len(ids)
                    item[2] += point
                    item[3] += sim
        del weights
    balanced = {}
    for key, (families, suites) in POOLS.items():
        n, k, point, sim = pools[key]
        check(n == len(families) * len(suites), "pool count")
        balanced[key] = dict(
            families=families,
            suites=suites,
            cells=n,
            family_questions=k,
            metrics=estimates(names, point / n, sim / n),
        )
    return dict(cells=cells, pools=balanced, draws=draws, seeds=SEEDS)


def keyed(path):
    data = {}
    for row in rows(path):
        key = row["model"], row["id"]
        check(key not in data, "duplicate feature or prediction", key)
        data[key] = row
    return data


def analyze(source, feature_path, forecast_path):
    cases = layout()
    facts = keyed(feature_path)
    predictions = keyed(forecast_path)
    x = features(facts.values(), cases)
    check(predictions.keys() == x.keys(), "forecast coverage")
    tally = Counter()

    def verified():
        for r in rows(source):
            key = (r["model"], r["id"], r["rep"], r["method"])
            check(
                key[:2] in x
                and r["suite"] == x[key[:2]].case.suite
                and key[2] in (0, 1)
                and key[3] in methods(r["suite"]),
                "identity",
            )
            tally[key] += 1
            check(tally[key] == 1, "duplicate assignment")
            yield r

    data = times(verified(), x, False)
    check(len(tally) == 63616, "assignment count")
    result = study(cases, facts, predictions, data)
    result["sha256"] = dict(
        rows=sha(source),
        forecasts=sha(forecast_path),
        features=sha(feature_path),
        protocol=sha(ROOT / "protocol/size.md"),
    )
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--rows", type=Path, default=ROOT / "derived/rows.jsonl")
    cli.add_argument("--features", type=Path, default=ROOT / "data/features.jsonl")
    cli.add_argument(
        "--forecasts", type=Path, default=ROOT / "output/prediction/predictions.jsonl"
    )
    cli.add_argument("--out", type=Path, default=ROOT / "derived/size.json")
    args = cli.parse_args()
    result = analyze(args.rows, args.features, args.forecasts)
    write(args.out, result)
    print(len(SERIES), "series,", len(SUITES), "suites", sha(args.out))
