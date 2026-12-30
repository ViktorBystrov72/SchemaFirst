"""Fit on source times alone, then verify frozen predictions before scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REQUESTS = ROOT / "data/requests.jsonl"
REQUESTS_SHA = "63583d99693f5827c8a046fbef16034bba4b6973ae81f2ddd47e3410266d1580"
PROTOCOL = ROOT / "protocol/prediction.md"
DOMAINS = ("bfcl", "graph", "sql")
FAMILIES = {
    "q35": ("q35_4", "q35_9", "q35_27"),
    "g4": ("g4_12", "g4_31"),
    "llama": ("llama_8",),
    "q3": ("q3_4", "q3_8"),
}
MODELS = tuple(m for ms in FAMILIES.values() for m in ms)
KNOWN = ("bfcl", "graph_csv", "graph_json", "graph_dot")
NEW = ("graph_xml", "graph_text", "sql_fixed", "sql_variable")
CHECKS = {
    "A": (("g4", "llama"), KNOWN),
    "B": (("q35",), NEW),
    "C": (("g4", "llama"), NEW),
    "source": (("q35",), KNOWN),
    "external": (("q3",), KNOWN + NEW),
    "C_graph": (("g4", "llama"), NEW[:2]),
    "C_SQL": (("g4", "llama"), NEW[2:]),
}
PRIMARY = ("A", "B", "C")
INTERVALS = PRIMARY + ("C_graph", "C_SQL")
NAMES = ("ridge", "zero", "constant", "format", "prompt", "k")
DRAWS, SEED = 20000, 886304
PERMUTATIONS, PERM_SEED = 2000, 886305


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def jsonl(path):
    with Path(path).open(encoding="utf-8") as src:
        for line in src:
            if line.strip():
                yield json.loads(line)


def domain(suite):
    return suite.split("_")[0]


def connected(rows):
    """Join matching messages, full definitions or original instances transitively."""
    parents = {t["id"]: t["id"] for t in rows}
    require(len(parents) == len(rows), "duplicate ID")
    seen = {}

    def root(i):
        while i != parents[i]:
            i = parents[i]
        return i

    for t in rows:
        i, d = t["id"], domain(t["suite"])
        messages = tuple(
            (
                m["role"],
                " ".join(
                    unicodedata.normalize("NFKC", m["content"]).casefold().split()
                ),
            )
            for m in t["messages"]
        )
        category = encode(t["catalog"][0]) if d == "bfcl" else int(i.rsplit("-", 1)[1])
        for k in (("messages", messages), (d, category)):
            small, large = sorted((root(i), root(seen.setdefault(k, i))))
            parents[large] = small
    return {i: root(i) for i in parents}


@dataclass(frozen=True, slots=True)
class Case:
    suite: str
    group: str
    fold: int


def layout():
    require(file_sha(REQUESTS) == REQUESTS_SHA, "source requests SHA-256")
    rows = [x for x in jsonl(REQUESTS) if x["suite"] in KNOWN + NEW]
    group = connected(rows)
    by_suite = defaultdict(Counter)
    for t in rows:
        by_suite[t["suite"]][group[t["id"]]] += 1
    folds = {}
    for d, n in zip(DOMAINS, (550, 48, 48), strict=True):
        sizes = [by_suite[s] for s in KNOWN + NEW if domain(s) == d]
        require(
            len(sizes[0]) == n and all(c == sizes[0] for c in sizes), "group counts"
        )
        for j, g in enumerate(
            sorted(sizes[0], key=lambda x: sha(("886303:" + x).encode()))
        ):
            require(g not in folds, "group crosses domains")
            folds[g] = j % 4
    result = {
        x["id"]: Case(x["suite"], group[x["id"]], folds[group[x["id"]]]) for x in rows
    }
    for s in KNOWN + NEW:
        count = Counter(t.fold for t in result.values() if t.suite == s)
        expected = [141, 176, 169, 172] if s == "bfcl" else [12] * 4
        require([count[i] for i in range(4)] == expected, "unexpected folds")
    return result


def integer(row, name, low, high):
    value = row[name]
    require(type(value) is int and low <= value <= high, f"{name} at {row.get('id')}")
    return value


@dataclass(frozen=True, slots=True)
class Input:
    case: Case
    prompt: int
    prefix: int
    width: int

    @property
    def k(self):
        return max(0, self.prefix - 1)

    def vector(self, k=None):
        if k is None:
            k = self.k
        return (
            math.log(self.prompt),
            math.log1p(k),
            k / (self.width - 1),
            k / math.sqrt(self.prompt),
        )


def features(records, cases):
    result = {}
    for row in records:
        m, i = row["model"], row["id"]
        require(
            m in MODELS and i in cases and row["suite"] == cases[i].suite,
            "feature identity",
        )
        require((m, i) not in result, "duplicate feature")
        w = 10 if m == "llama_8" else 16
        width = integer(row, "block", w, w)
        p = integer(row, "prompt_len", 1, 2**31 - 1)
        length = integer(row, "prefix_len", 1, width)
        result[m, i] = Input(cases[i], p, length, width)
    require(len(result) == len(MODELS) * len(cases), "missing feature")
    return dict(sorted(result.items()))


def source_key(model, suite):
    return model in FAMILIES["q35"] and suite in KNOWN


def times(records, inputs, training):
    """Accept only planned slots and keep held-out measurements out of fitting."""
    slots = {
        key: [0] * 4
        for key, x in inputs.items()
        if not training or source_key(key[0], x.case.suite)
    }
    for row in records:
        key = row["model"], row["id"]
        require(key in slots, f"unexpected model or task {key}")
        x = inputs[key]
        require(row["suite"] == x.case.suite, "suite changed")
        method = row["method"]
        if method in ("ar", "header", "wrong"):
            continue
        require(method in ("dflash", "schema"), "unknown method")
        integer(row, "block", x.width, x.width)
        integer(row, "prompt_len", x.prompt, x.prompt)
        length = integer(row, "prefix_len", 0, x.width)
        require(
            length == x.prefix or (method == "dflash" and length == 0), "changed prefix"
        )
        slot = integer(row, "rep", 0, 1) + (2 if method == "schema" else 0)
        require(not slots[key][slot], f"duplicate timing {key}")
        # Even at the upper bound, all 63,616 assignments fit in int64.
        slots[key][slot] = integer(row, "ns", 1, (2**63 - 1) // 63616)
    require(all(all(t) for t in slots.values()), "missing timing")
    return slots


def target(t):
    d0, d1, s0, s1 = t
    return math.log((d0 + d1) / (s0 + s1))


def median(pairs):
    """Use integer weights for an exact threshold at half the total mass."""
    total = sum(w for _, w in pairs)
    current = 0
    for y, w in sorted(pairs):
        current += w
        if current * 2 >= total:
            return y
    raise ValueError("empty median")


def ridge(vectors, ys, weights):
    """Unit penalty, unpenalized intercept and weights summing to the sample size."""
    n, total = len(ys), sum(weights)
    w = [weight * n / total for weight in weights]

    def dot(a, b):
        return math.fsum(x * y * z for x, y, z in zip(w, a, b, strict=True))

    cols = [[1.0] * n]
    means, scales = [], []
    for col in zip(*vectors, strict=True):
        mean = dot(cols[0], col) / n
        centered = [x - mean for x in col]
        scale = math.sqrt(dot(centered, centered) / n) if max(col) != min(col) else 0.0
        means.append(mean)
        scales.append(scale)
        cols.append([x / scale for x in centered] if scale else [0.0] * n)
    a = np.array([[dot(x, z) for z in cols] for x in cols])
    a[1:, 1:] += np.eye(len(cols) - 1)
    b = np.array([dot(x, ys) for x in cols])
    beta = np.linalg.solve(a, b)
    return {"means": means, "scales": scales, "beta": beta.tolist()}


def apply_ridge(fit, vector):
    coeff = fit["beta"]
    terms = [
        beta * (x - mean) / sd
        for x, mean, sd, beta in zip(
            vector, fit["means"], fit["scales"], coeff[1:], strict=True
        )
        if sd
    ]
    return math.fsum([coeff[0], *terms])


def train_fold(inputs, train, fold):
    keys = [k for k in sorted(train) if inputs[k].case.fold != fold]
    cells = [(m, inputs[m, i].case.suite) for m, i in keys]
    counts = Counter(cells)
    require(
        set(counts) == {(m, s) for m in FAMILIES["q35"] for s in KNOWN},
        "training cells",
    )
    held_out = {x.case.group for x in inputs.values() if x.case.fold == fold}
    groups = {inputs[k].case.group for k in keys}
    require(groups.isdisjoint(held_out), "overlapping group")
    lcm = math.lcm(*counts.values())
    weights = [lcm // counts[c] for c in cells]
    y = [target(train[k]) for k in keys]
    z = [inputs[k].vector() for k in keys]
    pairs = list(zip(y, weights, strict=True))
    return dict(
        n=len(keys),
        n_groups=len(groups),
        membership_sha256=sha(encode(keys)),
        ridge=ridge(z, y, weights),
        prompt=ridge([v[:1] for v in z], y, weights),
        k=ridge([(inputs[key].k,) for key in keys], y, weights),
        no_fraction=ridge([v[:2] + v[3:] for v in z], y, weights),
        constant=median(pairs),
        by_suite={
            s: median(
                [pair for pair, (_, t) in zip(pairs, cells, strict=True) if t == s]
            )
            for s in KNOWN
        },
    )


def predict(fit, x):
    z = x.vector()
    return dict(
        ridge=apply_ridge(fit["ridge"], z),
        zero=0.0,
        constant=fit["constant"],
        format=fit["by_suite"].get(x.case.suite, fit["constant"]),
        prompt=apply_ridge(fit["prompt"], z[:1]),
        k=apply_ridge(fit["k"], (x.k,)),
        no_fraction=apply_ridge(fit["no_fraction"], z[:2] + z[3:]),
    )


def manifest(inputs, train, feature_sha):
    expected = {k for k, x in inputs.items() if source_key(k[0], x.case.suite)}
    require(train.keys() == expected and len(train) == 2406, "training boundary")
    fits = [train_fold(inputs, train, fold) for fold in range(4)]
    rows = []
    for (model, uid), x in sorted(inputs.items()):
        rows.append(
            dict(
                model=model,
                id=uid,
                suite=x.case.suite,
                fold=x.case.fold,
                group=x.case.group,
                prompt_len=x.prompt,
                prefix_len=x.prefix,
                block=x.width,
                y_hat=predict(fits[x.case.fold], x),
            )
        )
    records = b"".join(encode(row) + b"\n" for row in rows)
    meta = dict(
        source_pairs=len(train),
        forecasts=len(rows),
        source_sha256=sha(encode([[*k, *train[k]] for k in sorted(train)])),
        features_sha256=feature_sha,
        requests_sha256=REQUESTS_SHA,
        code_sha256=file_sha(__file__),
        protocol_sha256=file_sha(PROTOCOL),
        predictions_sha256=sha(records),
        folds=fits,
    )
    return {"model.json": encode(meta) + b"\n", "predictions.jsonl": records}


def seal(bundle):
    return "".join(
        f"{sha(data)}  {name}\n" for name, data in sorted(bundle.items())
    ).encode()


def write_fit(folder, bundle):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    for name, content in bundle.items():
        (folder / name).write_bytes(content)
    (folder / "SHA256SUMS").write_bytes(seal(bundle))
    return sha(seal(bundle))


def verify_fit(folder, bundle):
    folder = Path(folder)
    require(
        (folder / "SHA256SUMS").read_bytes() == seal(bundle), "fit checksum mismatch"
    )
    for name, content in bundle.items():
        require((folder / name).read_bytes() == content, f"changed {name}")
    return sha(seal(bundle))


def group_layout(cases):
    result = {}
    for d in DOMAINS:
        suite = next(s for s in KNOWN + NEW if domain(s) == d)
        sizes = Counter(t.group for t in cases.values() if t.suite == suite)
        # All formats in the domain share the same components, as checked by layout.
        result[d] = {g: sizes[g] for g in sorted(sizes)}
    return result


def bootstrap(layouts, totals, draws=DRAWS, seed=SEED):
    """Reuse each group multiplicity across all models, formats and tests."""
    rng = np.random.Generator(np.random.PCG64(seed))
    sample = np.zeros((draws, len(INTERVALS), len(NAMES) - 1))
    for d in DOMAINS:
        n = len(layouts[d])
        sizes = np.array(list(layouts[d].values()), dtype=np.int64)
        values = totals[d].reshape(n, -1)
        for start in range(0, draws, 512):
            k = min(512, draws - start)
            selected = rng.integers(0, n, (k, n), dtype=np.int64)
            counts = np.bincount(
                (selected + n * np.arange(k)[:, None]).ravel(), minlength=k * n
            ).reshape(k, n)
            # The sample size varies when component sizes differ.
            means = np.einsum("ij,jk->ik", counts, values) / (counts @ sizes)[:, None]
            sample[start : start + k] += means.reshape(k, *sample.shape[1:])
    return sample


def observation(forecast, timings):
    y = target(timings)
    take = forecast["ridge"] > 0
    d = timings[0] + timings[1]
    s = timings[2] + timings[3]
    return [
        *(100 * abs(forecast[name] - y) for name in NAMES),
        float(take == (y > 0)),
        float(take),
        float(y > 0),
        y,
        forecast["ridge"],
    ], (d, s, s if take else d)


def statistics(means, wall, n):
    d, s, route = map(int, wall)
    return {
        "pairs": n,
        "mae_log100": dict(zip(NAMES, means[: len(NAMES)].tolist(), strict=True)),
        "sign_accuracy": float(means[-5]),
        "select_schema": float(means[-4]),
        "faster_schema": float(means[-3]),
        "mean_log_ratio": float(means[-2]),
        "mean_forecast": float(means[-1]),
        "pooled_ns": {"dflash": d, "schema": s, "routing": route},
        "routing_vs_dflash_pct": 100 * (d / route - 1),
        "routing_vs_schema_pct": 100 * (s / route - 1),
    }


def assess(cases, forecasts, measured, draws=DRAWS):
    """Average errors over formats, families and models. Compare routing totals."""
    layout_by_domain = group_layout(cases)
    indices = {
        d: {g: j for j, g in enumerate(groups)}
        for d, groups in layout_by_domain.items()
    }
    totals = {
        d: np.zeros((len(ix), len(INTERVALS), len(NAMES) - 1))
        for d, ix in indices.items()
    }
    by_suite = {
        s: sorted(i for i, c in cases.items() if c.suite == s) for s in KNOWN + NEW
    }
    checks = {}
    detailed = {m: {} for m in MODELS}
    for check, (families, suites) in CHECKS.items():
        avg = np.zeros(len(NAMES) + 5)
        wall = np.zeros(3, dtype=np.int64)
        n = 0
        for s in suites:
            d = domain(s)
            index = [indices[d][cases[i].group] for i in by_suite[s]]
            for family in families:
                models = FAMILIES[family]
                weight = 1 / (len(suites) * len(families) * len(models))
                for m in models:
                    values, times_ns = zip(
                        *(
                            observation(forecasts[m, i], measured[m, i])
                            for i in by_suite[s]
                        )
                    )
                    # Timing sums are integers and all four slots are positive.
                    elapsed = np.sum(times_ns, axis=0, dtype=np.int64)
                    vectors = np.asarray(values)
                    mean = vectors.mean(axis=0)
                    n += len(values)
                    wall += elapsed
                    avg += weight * mean
                    detailed[m][s] = statistics(mean, elapsed, len(values))
                    if check in INTERVALS:
                        deltas = vectors[:, 1 : len(NAMES)] - vectors[:, :1]
                        np.add.at(
                            totals[d][:, INTERVALS.index(check)], index, weight * deltas
                        )
        checks[check] = statistics(avg, wall, n)
    require(
        sum(checks[key]["pairs"] for key in (*PRIMARY, "source", "external"))
        == len(measured)
        == len(forecasts),
        "coverage",
    )
    sample = bootstrap(layout_by_domain, totals, draws=draws)
    points = sum(
        totals[d].sum(axis=0) / sum(layout_by_domain[d].values()) for d in DOMAINS
    )
    bounds = np.quantile(sample, [0.025, 0.05, 0.975], axis=0, method="linear")
    for p, name in enumerate(INTERVALS):
        section = checks[name]
        error = section["mae_log100"]
        section["improvement"] = {}
        for j, base in enumerate(NAMES[1:]):
            diff = error[base] - error["ridge"]
            require(
                math.isclose(diff, points[p, j], rel_tol=1e-10, abs_tol=1e-10),
                "weights",
            )
            lo, lower, hi = map(float, bounds[:, p, j])
            entry = dict(point=diff, lower95=lower, ci95=[lo, hi])
            if name in PRIMARY:
                entry["passed"] = lower > 0
            section["improvement"][base] = entry
        if name in PRIMARY:
            section["passed"] = all(
                test["passed"] for test in section["improvement"].values()
            )
    return {
        "transfer_supported": all(checks[name]["passed"] for name in PRIMARY),
        "checks": checks,
        "by_model": detailed,
        "groups": {d: len(gs) for d, gs in layout_by_domain.items()},
        "bootstrap": {"seed": SEED, "draws": draws, "refit": False},
    }


def permute_cell(keys, inputs, measured, fits, generator, repeats):
    """Hold each question and fit fixed. Recompute every term involving K."""
    counts = Counter(inputs[k].k for k in keys)
    if len(counts) == 1:
        return counts, np.zeros(repeats)
    levels = sorted(counts)
    k_index = {k: j for j, k in enumerate(levels)}
    actual = np.array([k_index[inputs[k].k] for k in keys])
    # Width is at most 16. Cache one prediction per possible length.
    errors = []
    for key in keys:
        x = inputs[key]
        model = fits[x.case.fold]["ridge"]
        y = target(measured[key])
        errors.append([100 * abs(apply_ridge(model, x.vector(k)) - y) for k in levels])
    values = np.asarray(errors)
    row = np.arange(len(keys))
    original = values[row, actual]
    order = generator.permuted(np.broadcast_to(actual, (repeats, len(keys))), axis=1)
    return counts, (values[row, order] - original).mean(axis=1)


def permutation_summary(deltas):
    return {
        "mae_change_mean": float(deltas.mean()),
        "permutation_percentiles": np.quantile(
            deltas, [0.025, 0.975], method="linear"
        ).tolist(),
    }


def diagnostics(inputs, measured, fits, forecasts, repeats=PERMUTATIONS):
    generator = np.random.Generator(np.random.PCG64(PERM_SEED))
    cells = defaultdict(list)
    for key in sorted(inputs):
        cells[key[0], inputs[key].case.suite].append(key)
    by_model = {m: {} for m in MODELS}
    differences = {}
    for m in MODELS:
        for s in KNOWN + NEW:
            counts, delta = permute_cell(
                cells[m, s], inputs, measured, fits, generator, repeats
            )
            differences[m, s] = delta
            by_model[m][s] = dict(
                k_counts=dict(counts),
                constant_k=len(counts) == 1,
                **permutation_summary(delta),
            )
    changes = {}
    for name, (families, suites) in CHECKS.items():
        combined = np.zeros(repeats)
        for s in suites:
            for f in families:
                for m in FAMILIES[f]:
                    combined += differences[m, s] / (
                        len(suites) * len(families) * len(FAMILIES[f])
                    )
        changes[name] = permutation_summary(combined)
    llama = {}
    for s in KNOWN + NEW:
        keys = cells["llama_8", s]
        llama[s] = {
            variant: math.fsum(
                100 * abs(forecasts[key][variant] - target(measured[key]))
                for key in keys
            )
            / len(keys)
            for variant in ("ridge", "no_fraction")
        }
    for label, suites in (("known", KNOWN), ("new", NEW), ("all", KNOWN + NEW)):
        llama[label] = {
            variant: math.fsum(llama[s][variant] for s in suites) / len(suites)
            for variant in ("ridge", "no_fraction")
        }
    return {
        "permutation": dict(
            seed=PERM_SEED, draws=repeats, checks=changes, by_model=by_model
        ),
        "llama_mae_log100": llama,
    }


def run(args):
    cases = layout()
    inputs = features(jsonl(args.features), cases)
    training = args.command == "fit"
    measured = times(jsonl(args.rows), inputs, training)
    train = {k: t for k, t in measured.items() if source_key(k[0], cases[k[1]].suite)}
    bundle = manifest(inputs, train, file_sha(args.features))
    if training:
        digest = write_fit(args.out, bundle)
        print(f"fit {len(train)} → {len(inputs)}. SHA256SUMS {digest}")
        return
    digest = verify_fit(args.fit, bundle)
    if args.seal:
        require(args.seal == digest, "external seal mismatch")
    forecasts = {
        (r["model"], r["id"]): r["y_hat"]
        for r in map(json.loads, bundle["predictions.jsonl"].splitlines())
    }
    result = assess(cases, forecasts, measured)
    fits = json.loads(bundle["model.json"])["folds"]
    result.update(diagnostics(inputs, measured, fits, forecasts))
    result.update(fit_sha256=digest, rows_sha256=file_sha(args.rows))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as dest:
        dest.write(encode(result) + b"\n")
    print(
        f"score {len(measured)}. transfer_supported={result['transfer_supported']}. {file_sha(args.out)}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("fit", "score"):
        p = sub.add_parser(command)
        p.add_argument("--features", type=Path, required=True)
        p.add_argument("--rows", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if command == "score":
            p.add_argument("--fit", type=Path, required=True)
            p.add_argument(
                "--seal",
                help="Check the pre-transfer digest of SHA256SUMS.",
            )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
