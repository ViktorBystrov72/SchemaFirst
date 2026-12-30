"""Secondary paired contrasts of graph representations and SQL projections."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from math import isclose
from pathlib import Path
import re

import numpy as np

from assets import MODELS, ROOT, SUITES, check, read, rows, sha, write
from cases import REQUEST_SHA256, load_cases
from effects import DRAWS, SEEDS, ci, draw_weights, load
from predict import domain, layout


METHODS = ("ar", "dflash", "schema", "wrong")
FORMS = {name: [s for s in SUITES if domain(s) == name] for name in ("graph", "sql")}
CONTRASTS = (
    ("graph_csv", "graph_dot"),
    ("graph_json", "graph_xml"),
    ("sql_fixed", "sql_variable"),
)
QUALITY = [(m, k) for k in ("strict", "semantic") for m in METHODS]
FEATURES = ROOT / "data/features.jsonl"


def graph_shape(text):
    """Infer path or cycle using only the public user message."""
    edges = re.findall(r"From ([A-Z]) to ([A-Z]), the cost is ([1-9]\d*)\.", text)
    check(len(edges) in (2, 4, 7), "edge count")
    check(
        text == " ".join(f"From {a} to {b}, the cost is {w}." for a, b, w in edges),
        "graph syntax",
    )
    starts = [a for a, _, _ in edges]
    ends = [b for _, b, _ in edges]
    check(ends[:-1] == starts[1:] and len(set(starts)) == len(edges), "broken path")
    cycle = ends[-1] == starts[0]
    check(cycle or ends[-1] not in starts, "interior return")
    return len(edges), "cycle" if cycle else "path"


def align(public, cases, name):
    """Use the row order from effects.study for shared bootstrap indices."""
    labels = sorted({x.group for x in cases.values() if domain(x.suite) == name})
    check(len(labels) == 48, "group count")
    order = {}
    for suite in FORMS[name]:
        by_group = {x.group: uid for uid, x in cases.items() if x.suite == suite}
        check(
            len(by_group)
            == sum(x.suite == suite for x in cases.values())
            == len(labels)
            and set(by_group) == set(labels),
            "one task per group",
            suite,
        )
        order[suite] = [by_group[g] for g in labels]

    numbers, shapes, same = [], [], []
    for ids in zip(*order.values(), strict=True):
        suffix = {int(i.rsplit("-", 1)[1]) for i in ids}
        check(len(suffix) == 1, "task number mismatch")
        numbers.append(suffix.pop())
        messages = [public[i]["messages"] for i in ids]
        check(all(len(m) == 1 and m[0]["role"] == "user" for m in messages), "turn")
        texts = [m[0]["content"] for m in messages]
        if name == "graph":
            check(len(set(texts)) == 1, "graph changed across formats")
            shapes.append(graph_shape(texts[0]))
        else:
            parts = [
                re.fullmatch(
                    r"List (.+) for shipments weighing at least ([1-9]\d*) and going to (.+)\.",
                    t,
                )
                for t in texts
            ]
            check(
                all(parts)
                and parts[0][1] == "shipment_id, city, weight"
                and parts[0].groups()[1:] == parts[1].groups()[1:],
                "SQL mismatch",
            )
            same.append(texts[0] == texts[1])
    check(sorted(numbers) == list(range(48)), "task coverage")
    if name == "sql":
        check(sum(same) == 12, "projection counts")
        masks = {"same_projection": np.array(same), "other_projection": ~np.array(same)}
    else:
        counts = Counter(shapes)
        check(len(counts) == 6 and set(counts.values()) == {8}, "graph strata")
        masks = {}
        for n, kind in sorted(counts):
            masks[f"edges_{n}"] = np.array([x == n for x, _ in shapes])
            masks[kind] = np.array([k == kind for _, k in shapes])
            masks[f"edges_{n}_{kind}"] = masks[f"edges_{n}"] & masks[kind]
    return labels, order, masks


def public_features(source, cases):
    result = {}
    for r in source:
        model, uid = r["model"], r["id"]
        w = 10 if model == "llama_8" else 16
        check(
            model in MODELS
            and cases[uid].suite == r["suite"]
            and (model, uid) not in result,
            "unexpected feature",
        )
        check(
            r["prompt_len"] > 0
            and r["block"] == w
            and 2 <= r["prefix_len"] == len(r["schema"]) <= w,
            "public lengths",
        )
        result[model, uid] = r
    check(len(result) == len(cases) * len(MODELS), "missing features")
    return result


def input_stats(left, right):
    pairs = list(zip(left, right, strict=True))
    k = np.array([(a["prefix_len"] - 1, b["prefix_len"] - 1) for a, b in pairs])
    p = np.array([(a["prompt_len"], b["prompt_len"]) for a, b in pairs])
    return dict(
        k_left=float(k[:, 0].mean()),
        k_right=float(k[:, 1].mean()),
        k_delta=float((k[:, 0] - k[:, 1]).mean()),
        equal_k=int(np.count_nonzero(k[:, 0] == k[:, 1])),
        equal_hint=sum(a["schema"] == b["schema"] for a, b in pairs),
        p_left=float(p[:, 0].mean()),
        p_right=float(p[:, 1].mean()),
        p_delta=float((p[:, 0] - p[:, 1]).mean()),
        equal_p=int(np.count_nonzero(p[:, 0] == p[:, 1])),
    )


def observations(table, model, suite, features):
    """One row per original task, with equal repeat weights."""
    values = []
    for f in features:
        for rep in (0, 1):
            t = {m: table[model, suite, m][f["id"], rep] for m in METHODS}
            for m, r in t.items():
                check(
                    r["prompt_len"] == f["prompt_len"]
                    and r["block"] == f["block"]
                    and r["prefix_len"]
                    == (f["prefix_len"] if m in ("wrong", "schema") else 0),
                    "changed input",
                    model,
                    suite,
                    m,
                )
            d, s = t["dflash"], t["schema"]
            used = s["first"] == "schema"
            values.append(
                [
                    d["ns"],
                    s["ns"],
                    d["rounds"],
                    s["rounds"],
                    d["accepted"],
                    s["accepted"],
                    used,
                    s["accepted"] if used else 0,
                    *(t[m][k] for m, k in QUALITY),
                ]
            )
    raw = np.array(values, dtype=np.float64)
    check(raw[:, :2].min() > 0 and raw[:, :2].max() * len(raw) < 2**53, "clock range")
    return (raw[::2] + raw[1::2]) / 2


def metrics(v):
    d, s, nd, ns, ad, ac, applied, hits, *scores = np.moveaxis(v, -1, 0)
    result = dict(
        dflash_ms=d / 1e6,
        schema_ms=s / 1e6,
        saved_ms=(d - s) / 1e6,
        throughput_pct=(d - s) / s * 100,
        dflash_passes=nd,
        schema_passes=ns,
        passes_saved=nd - ns,
        dflash_accepted=ad,
        schema_accepted=ac,
        extra_first_tokens=ac - ad,
        schema_applied_pct=applied * 100,
        schema_direct_tokens=hits,
    )
    for (m, k), x in zip(QUALITY, scores, strict=True):
        result[f"{m}_{k}_pct"] = x * 100
    for k in ("strict", "semantic"):
        result[f"{k}_change_pp"] = result[f"schema_{k}_pct"] - result[f"dflash_{k}_pct"]
    return result


def estimates(values, weights, mask=None):
    if mask is not None:
        values = values[mask]
        weights = weights[:, mask]
    count = weights.sum(axis=1)
    keep = count > 0
    check(keep.any() and len(values) == weights.shape[1], "empty resample")
    totals = weights @ values
    return metrics(values.mean(axis=0)), metrics(totals[keep] / count[keep, None])


def describe(point, boot, n):
    return {
        "questions": n,
        "draws": len(boot["saved_ms"]),
        **{name: ci(x, boot[name]) for name, x in point.items()},
    }


def compare(a, b):
    """Subtract estimates under the same group multiplicities."""
    return {
        (k[:-4] + "_pp" if k.endswith("_pct") else k): x - b[k] for k, x in a.items()
    }


def difference(left, right, x, y, mask=None):
    if mask is not None:
        left = [r for r, keep in zip(left, mask, strict=True) if keep]
        right = [r for r, keep in zip(right, mask, strict=True) if keep]
    point, boot = (compare(a, b) for a, b in zip(x, y, strict=True))
    return {"input": input_stats(left, right), **describe(point, boot, len(left))}


def check_effects(result, reference):
    def close(x, y):
        check(isclose(x, y, rel_tol=1e-10, abs_tol=1e-9), "effects mismatch", x, y)

    pair = reference["pairs"]["dflash__schema"]
    check(pair["questions"] == pair["groups"] == result["questions"], "question count")
    for key in (
        "saved_ms",
        "throughput_pct",
        "passes_saved",
        "extra_first_tokens",
        "strict_change_pp",
    ):
        for name in ("estimate", "low", "high"):
            close(result[key][name], pair[key][name])
    for method in METHODS:
        r = reference["methods"][method]
        check(r["n"] == 2 * result["questions"], "method count")
        for key in ("strict", "semantic"):
            close(result[f"{method}_{key}_pct"]["estimate"], 100 * r[key] / r["n"])
        if method in ("dflash", "schema"):
            close(result[method + "_ms"]["estimate"], r["means"]["ns"] / 1e6)
            close(result[method + "_passes"]["estimate"], r["means"]["rounds"])
            close(result[method + "_accepted"]["estimate"], r["means"]["accepted"])
    schema = reference["methods"]["schema"]
    close(
        result["schema_applied_pct"]["estimate"],
        100 * schema["first_sources"].get("schema", 0) / schema["n"],
    )


def study(table, effects, public, cases, features, draws=DRAWS):
    check(effects["draws"] == draws and effects["seeds"] == SEEDS, "bootstrap design")
    output = {m: dict(cells={}, contrasts={}, graphs={}, sql={}) for m in MODELS}
    for name, suites in FORMS.items():
        labels, order, masks = align(public, cases, name)
        weights = draw_weights(labels, SEEDS[name], draws)
        for m, result in output.items():
            inputs = {s: [features[m, i] for i in order[s]] for s in suites}
            obs, whole = {}, {}
            for s in suites:
                obs[s] = observations(table, m, s, inputs[s])
                whole[s] = estimates(obs[s], weights)
                cell = describe(*whole[s], len(labels))
                check_effects(cell, effects["cells"][m][s])
                result["cells"][s] = cell
                if name == "graph":
                    result["graphs"][s] = {
                        k: describe(*estimates(obs[s], weights, flag), int(flag.sum()))
                        for k, flag in masks.items()
                    }
            for a, b in CONTRASTS:
                if a not in suites:
                    continue
                item = difference(inputs[a], inputs[b], whole[a], whole[b])
                result["contrasts"][f"{a}__{b}"] = item
                if name == "sql":
                    check(
                        item["input"]["equal_hint"] == len(labels), "SQL hint changed"
                    )
                    for k, flag in masks.items():
                        result["sql"][k] = difference(
                            inputs[a],
                            inputs[b],
                            estimates(obs[a], weights, flag),
                            estimates(obs[b], weights, flag),
                            flag,
                        )
    return dict(models=output, draws=draws, seeds={k: SEEDS[k] for k in FORMS})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, default=ROOT / "derived/rows.jsonl")
    p.add_argument("--effects", type=Path, default=ROOT / "derived/effects.json")
    p.add_argument("--out", type=Path, default=ROOT / "derived/formats.json")
    args = p.parse_args()
    effects = read(args.effects)
    source = sha(args.rows)
    check(effects["source"] == source, "different time table")
    public, cases = load_cases(), layout()
    features = public_features(rows(FEATURES), cases)
    table = load(rows(args.rows), cases)
    result = study(table, effects, public, cases, features)
    result.update(
        source=source,
        effects=sha(args.effects),
        features=sha(FEATURES),
        requests=REQUEST_SHA256,
    )
    write(args.out, result)
    print(
        "Paired contrasts",
        sum(len(r["contrasts"]) for r in result["models"].values()),
        "sha256",
        sha(args.out),
    )


if __name__ == "__main__":
    main()
