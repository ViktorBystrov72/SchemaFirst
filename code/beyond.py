"""Does DFlash accepting beyond K predict smaller savings on the other repeat?

This is the secondary association in protocol/progress.md. The classes use a
measurement. They are not inputs to the sealed pre-generation prediction.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from dataclasses import dataclass

import numpy as np

from assets import ROOT, MODELS, SUITES, FAMILIES, check, rows, sha, write
from effects import DRAWS, SEEDS, draw_weights, load
from mechanism import METHOD, check_question, validate
from plan import methods
from predict import CHECKS, domain, layout
from size import keyed
from ledger import verify
from run import check_seal
from secondary import validate as validate_receipt

GROUPS = ("source", "A", "B", "C", "external")
METRICS = ("passes", "ms", "latency_pp")
SLICES = ("all", "same_ids", "five_groups")
DIRECTIONS = ("class0", "class1", "combined")


@dataclass(frozen=True)
class Question:
    group: int
    k: int
    same: bool
    beyond: tuple[bool, bool]
    values: tuple[tuple[float, float, float], tuple[float, float, float]]


def arm(model, suite):
    tests = [
        k for k in GROUPS if FAMILIES[model] in CHECKS[k][0] and suite in CHECKS[k][1]
    ]
    check(len(tests) == 1, "ambiguous split", model, suite)
    return tests[0]


def question(by_rep, group, feature):
    """Include only actual S verifications with a common anchor on both repeats."""
    check(len(by_rep) == 2, "replicates")
    check_question(by_rep, "H" if feature["suite"] == "bfcl" else "R")
    k = len(feature["schema"]) - 1
    eligible = True
    same = True
    labels = []
    values = []
    for entry in by_rep:
        d, s = entry["D"], entry["S"]
        check(
            s["prefix_len"] == k + 1 == feature["prefix_len"]
            and d["block"] == feature["block"]
            and d["prompt_len"] == feature["prompt_len"],
            "inconsistent precomputed inputs",
        )
        if not (
            s["first"] == "schema"
            and d["first"] == "dflash"
            and s["agree"]
            and d["agree"]
        ):
            eligible = False
        labels.append(d["accepted"] > k)
        same &= d["ids_sha"] == s["ids_sha"]
        difference = d["ns"] - s["ns"]
        values.append(
            (d["rounds"] - s["rounds"], difference / 1e6, 100 * difference / d["ns"])
        )
    if not eligible:
        return None
    return Question(group, k, same, tuple(labels), tuple(values))


def rounded(v):
    # Suppress insignificant differences in floating-point reduction order.
    return round(float(v), 10) + 0.0


def statistics(estimate):
    """The first row is the original sample. Undefined contrasts use NaN internally."""
    good = np.isfinite(estimate[:, 0])
    check(np.all(np.isfinite(estimate) == good[:, None]), "partial point")
    boot = estimate[1:][good[1:]]
    out = dict(draws=len(boot))
    if len(boot):
        band = np.quantile(boot, [0.025, 0.975], axis=0, method="linear")
    for j, name in enumerate(METRICS):
        out[name] = dict(
            estimate=rounded(estimate[0, j]) if good[0] else None,
            low=rounded(band[0, j]) if len(boot) else None,
            high=rounded(band[1, j]) if len(boot) else None,
        )
    out["positive"] = bool(np.all(estimate[0, :2] > 0)) if good[0] else None
    out["positive_bounds"] = bool(np.all(band[0, :2] > 0)) if len(boot) else None
    return out


def divide(total, weight):
    return np.divide(
        total,
        weight[:, None],
        where=weight[:, None] > 0,
        out=np.full_like(total, np.nan),
    )


def strata(entries, replicate, weights, minimum):
    """Calculate sum h * (mean0 - mean1) without dividing by either arm size."""
    table = defaultdict(lambda: [[], []])
    for q in entries:
        table[q.k][int(q.beyond[replicate])].append(q)
    numer = np.zeros((len(weights), len(METRICS)))
    denom = np.zeros(len(weights))
    strata_info = {}
    for k, groups in sorted(table.items()):
        groups_n = [len({v.group for v in g}) for g in groups]
        info = dict(n=list(map(len, groups)), distinct_groups=groups_n)
        strata_info[str(k)] = info
        info["overlap"] = min(groups_n) >= minimum
        if not info["overlap"]:
            continue
        # Avoid a dense product over all 550 groups for a sparse K stratum.
        idx = sorted({v.group for g in groups for v in g})
        order = {gid: i for i, gid in enumerate(idx)}
        totals = np.zeros((len(idx), 2, len(METRICS) + 1))
        for j, observations in enumerate(groups):
            for q in observations:
                totals[order[q.group], j, :] += (1, *q.values[1 - replicate])
        sums = np.einsum("ig,gjv->ijv", weights[:, idx], totals, optimize=False)
        n0, n1 = sums[:, 0, 0], sums[:, 1, 0]
        n = n0 + n1
        inv = np.divide(1.0, n, out=np.zeros_like(n), where=n > 0)
        h = n0 * n1 * inv
        diff = (sums[:, 0, 1:] * n1[:, None] - sums[:, 1, 1:] * n0[:, None]) * inv[
            :, None
        ]
        info["weight"] = rounded(h[0])
        info["means"] = [
            {
                name: rounded(sums[0, j, i + 1] / sums[0, j, 0])
                for i, name in enumerate(METRICS)
            }
            for j in range(2)
        ]
        info["difference"] = {
            name: rounded(diff[0, i] / h[0]) for i, name in enumerate(METRICS)
        }
        info["draws"] = int(np.count_nonzero(h[1:]))
        denom += h
        numer += diff
    return numer, denom, strata_info


def cell(items, weights):
    """Within a cell, use the overlap size as weight across K and repeat direction."""
    valid = [q for q in items if q is not None]
    same = [q for q in valid if q.same]
    result = dict(n=len(items), eligible=len(valid), same=len(same), paths={})
    samples = {}
    for name in SLICES:
        source = same if name == "same_ids" else valid
        minimum = 5 if name == "five_groups" else 1
        directions = {}
        states = []
        for j, label in enumerate(DIRECTIONS[:2]):
            a, w, info = strata(source, j, weights, minimum)
            entry = divide(a, w)
            directions[label] = dict(
                stats=statistics(entry), strata=info, weight=rounded(w[0])
            )
            states.append((a, w))
        totals = states[0][0] + states[1][0]
        norm = states[0][1] + states[1][1]
        combined = divide(totals, norm)
        samples[name] = combined
        directions["combined"] = dict(
            stats=statistics(combined), weight=rounded(norm[0])
        )
        result["paths"][name] = directions
    return result, samples


def pool(samples):
    """A draw contributes one vote per cell that still has any overlap."""
    check(len(samples) > 0, "missing cells")
    n = len(next(iter(samples.values())))
    totals = np.zeros((n, len(METRICS)))
    counts = np.zeros(n, dtype=np.int64)
    by_sign = {"positive": [], "contrary": [], "no_overlap": []}
    for key, sim in sorted(samples.items()):
        ok = np.isfinite(sim[:, 0])
        counts += ok
        totals[ok] += sim[ok]
        if not ok[0]:
            label = "no_overlap"
        else:
            label = "positive" if np.all(sim[0, :2] > 0) else "contrary"
        by_sign[label].append(key)
    stats = statistics(divide(totals, counts))
    decisions = (stats["positive"], stats["positive_bounds"])
    return dict(
        cells=len(samples),
        supported_cells=int(counts[0]),
        draws_by_cells={
            str(k): v for k, v in sorted(Counter(map(int, counts[1:])).items())
        },
        by_sign=by_sign,
        stats=stats,
        direction_supported=all(decisions) if None not in decisions else None,
    )


def study(source, feature_file, draws=DRAWS):
    cases = layout()
    facts = keyed(feature_file)
    data = load(rows(source), cases)
    check(sum(map(len, data.values())) == 63616 and len(facts) == 7952, "coverage")
    for table in data.values():
        for r in table.values():
            validate(r)
    cells = {}
    bundles = {name: defaultdict(dict) for name in SLICES}
    for d, seed in SEEDS.items():
        groups = sorted({c.group for c in cases.values() if domain(c.suite) == d})
        pos = {g: i for i, g in enumerate(groups)}
        weights = np.vstack((np.ones(len(groups)), draw_weights(groups, seed, draws)))
        for s in SUITES:
            if domain(s) != d:
                continue
            ids = sorted(key for key, case in cases.items() if case.suite == s)
            for model in MODELS:
                questions = []
                for uid in ids:
                    reps = [
                        {METHOD[k]: data[model, s, k][uid, j] for k in methods(s)}
                        for j in (0, 1)
                    ]
                    feature = facts[model, uid]
                    check(feature["suite"] == s, "suite")
                    questions.append(question(reps, pos[cases[uid].group], feature))
                label = model + "." + s
                split = arm(model, s)
                result, samples = cell(questions, weights)
                cells[label] = dict(split=split, **result)
                for name, series in samples.items():
                    bundles[name][split][label] = series
                    if split in ("A", "B", "C"):
                        bundles[name]["held"][label] = series
        del weights
    sizes = {"source": 12, "A": 12, "B": 12, "C": 12, "held": 36, "external": 16}
    pools = {}
    for name, groups in bundles.items():
        check({k: len(v) for k, v in groups.items()} == sizes, "split coverage")
        pools[name] = {s: pool(v) for s, v in groups.items()}
    return dict(models=cells, pools=pools, draws=draws, seeds=SEEDS)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--rows", type=Path, default=ROOT / "derived/rows.jsonl")
    cli.add_argument("--out", type=Path, default=ROOT / "derived/beyond.json")
    args = cli.parse_args()
    protocol = ROOT / "protocol/progress.md"
    features = ROOT / "data/features.jsonl"
    pin, guard = verify(), check_seal()
    receipt = validate_receipt(pin)
    source = sha(args.rows)
    record = study(args.rows, features)
    check(
        pin == verify()
        and guard == check_seal()
        and receipt == validate_receipt(pin)
        and source == sha(args.rows),
        "analysis inputs changed",
    )
    write(
        args.out,
        dict(
            source=source,
            pin=pin,
            forecast=guard,
            secondary=receipt,
            features=sha(features),
            protocol=sha(protocol),
            **record,
        ),
    )
    print(
        "Cells with support",
        record["pools"]["all"]["held"]["supported_cells"],
        sha(args.out),
    )


if __name__ == "__main__":
    main()
