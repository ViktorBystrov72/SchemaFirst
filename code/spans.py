"""Estimate when the BFCL arguments braces appear in the emitted steps."""

from __future__ import annotations

from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
import tokenizers

from assets import CACHE, MODELS, ROOT, check, paths, read, sha, write
from cases import COUNTS, digest
from decode_audit import VERSION, check_text
from ledger import PIN, verify
from predict import layout
from quality import _DECODER
from run import check_seal
from verify import check_block, committed, folder, inputs, load_block

METHODS = ("ar", "dflash", "schema")
SLOTS = tuple((m, r) for m in METHODS for r in (0, 1))
EXCLUDED = ("unfinished", "malformed", "ambiguous", "different_ids")
FIELDS = ("before", "span", "after", "through_end", "full")
SEED, DRAWS = 886306, 20_000
PROTOCOL = ROOT / "protocol/spans.md"
SPACE = re.compile(r"[ \r\t\n]*")


@dataclass(frozen=True, slots=True)
class Mark:
    """One-based character, token and step numbers. Elapsed nanoseconds."""

    char: int
    token: int
    step: int
    ns: int
    shared: bool


@dataclass(frozen=True, slots=True)
class Trial:
    ids: tuple[int, ...]
    ns: int
    status: str
    opening: Mark | None = None
    closing: Mark | None = None

    @property
    def zero(self):
        return self.status == "ok" and self.opening.step == self.closing.step

    def times(self, full_only):
        if full_only:
            return (self.ns,)
        a, b = self.opening.ns, self.closing.ns
        check(0 < a <= b <= self.ns, "boundary order")
        return a, b - a, self.ns - b, b, self.ns


def locations(text):
    """Character positions of the outer arguments braces in the exact text."""
    # Parse the entire record first. Reject additional objects, duplicate
    # keys at any level, NaN, infinity and trailing text.
    obj = _DECODER.decode(text.strip())
    check(
        isinstance(obj, dict)
        and obj.keys() == {"name", "arguments"}
        and isinstance(obj["arguments"], dict)
        and isinstance(obj["name"], str)
        and obj["name"].strip(),
        "expected exactly one function call",
    )
    digest(obj)  # Decoded strings must be valid UTF-8.
    pos = len(text) - len(text.lstrip()) + 1
    for _ in range(2):
        name, pos = _DECODER.raw_decode(text, SPACE.match(text, pos).end())
        colon = SPACE.match(text, pos).end()
        start = SPACE.match(text, colon + 1).end()
        _, end = _DECODER.raw_decode(text, start)
        if name == "arguments":
            check(text[start] == "{" and text[end - 1] == "}", "object boundary")
            return start + 1, end
        pos = SPACE.match(text, end).end() + 1
    raise ValueError("missing arguments key")


def _positions(tok, ids, text):
    """Locate full text prefixes, including punctuation inside larger tokens."""
    try:
        chars = locations(text)
    except (ValueError, OverflowError, RecursionError):
        return "malformed", ()
    prefixes = [""]
    # EOS has already been checked. Decode each complete prefix because
    # one UTF-8 character can span several IDs.
    for i in range(1, len(ids)):
        prefixes.append(tok.decode(list(ids[:i]), skip_special_tokens=False))
    check(prefixes[-1] == text, "full text mismatch")
    edges = []
    for char in chars:
        target = text[:char]
        seen = [s.startswith(target) for s in prefixes]
        first = seen.index(True)
        if not all(seen[first:]):
            return "ambiguous", ()
        shared = prefixes[first - 1] != target[:-1] or prefixes[first] != target
        edges.append((char, first, shared))
    check(edges[0][1] <= edges[1][1], "closing brace before opening brace")
    return "ok", tuple(edges)


def timing(tok, row, stops, cache):
    """Decode the original IDs and map boundaries to this trial clock."""
    check_text(tok, row, stops)
    ids = tuple(row["ids"])
    ns = row["ns"]
    last = row["ready_ns"]
    check(type(ns) is int and type(last) is int and 0 < last < ns, "trial time")
    totals = []
    used = 0
    for stage in row["log"]:
        count, instant = stage[4], stage[6]
        check(
            type(count) is int
            and count > 0
            and type(instant) is int
            and last < instant <= ns,
            "step order",
        )
        used += count
        totals.append(used)
        last = instant
    check(used == len(ids), "emitted token count")
    if not row["done"]:
        return Trial(ids, ns, "unfinished")
    # Cache positions for one tokenizer and one block. Even when IDs
    # match, read the timestamps from this trial alone.
    if ids not in cache:
        cache[ids] = _positions(tok, ids, row["text"])
    status, edges = cache[ids]
    marks = []
    for char, token, shared in edges:
        index = bisect_left(totals, token)
        marks.append(Mark(char, token, index + 1, row["log"][index][6], shared))
    return Trial(ids, ns, status, *marks)


def _fraction(n, total):
    return {"n": n, "denominator": total, "share": n / total if total else None}


def cohorts(grid):
    """Keep both overlapping and first-priority exclusion reasons."""
    common, positive, zeros = [], [], []
    reasons, any_reason, reason = Counter(), Counter(), {}
    for uid in sorted(grid):
        records = grid[uid]
        check(
            records.keys() == set(SLOTS), "expected three methods and two repeats", uid
        )
        failed = {x.status for x in records.values()} - {"ok"}
        if len({x.ids for x in records.values()}) > 1:
            failed.add("different_ids")
        check(failed <= set(EXCLUDED), "unknown exclusion reason")
        any_reason.update(failed)
        reason[uid] = next((x for x in EXCLUDED if x in failed), "kept")
        reasons[reason[uid]] += 1
        if not failed:
            common.append(uid)
            (zeros if any(x.zero for x in records.values()) else positive).append(uid)

    coverage = {
        "questions": len(grid),
        "exclusive": {k: _fraction(reasons[k], len(grid)) for k in (*EXCLUDED, "kept")},
        "overlap": {k: _fraction(any_reason[k], len(grid)) for k in EXCLUDED},
        "zero_questions": _fraction(len(zeros), len(common)),
        "methods": {},
    }
    for m in METHODS:
        trials = [v[m, r] for v in grid.values() for r in (0, 1)]
        selected = [grid[u][m, r] for u in common for r in (0, 1)]
        status = Counter(x.status for x in trials)
        coverage["methods"][m] = {
            "events": len(trials),
            "completed": _fraction(len(trials) - status["unfinished"], len(trials)),
            "located": _fraction(status["ok"], len(trials)),
            "malformed": _fraction(status["malformed"], len(trials)),
            "ambiguous": _fraction(status["ambiguous"], len(trials)),
            "zero_located": _fraction(sum(x.zero for x in trials), status["ok"]),
            "zero": _fraction(sum(x.zero for x in selected), len(selected)),
            "same_token": _fraction(
                sum(x.opening.token == x.closing.token for x in selected), len(selected)
            ),
            "open_shared": _fraction(
                sum(x.opening.shared for x in selected), len(selected)
            ),
            "close_shared": _fraction(
                sum(x.closing.shared for x in selected), len(selected)
            ),
        }
    return (
        coverage,
        reason,
        dict(all=sorted(grid), common=common, positive=positive, with_zero=zeros),
    )


def _draws(n, draws=DRAWS, seed=SEED):
    """Shared multiplicities of all original groups across subsets."""
    check(0 < n <= 550 and draws > 0, "resample size")
    rng = np.random.Generator(np.random.PCG64(seed))
    weights = np.empty((draws, n), dtype=np.int16)
    for start in range(0, draws, 512):
        k = min(512, draws - start)
        selected = rng.integers(0, n, (k, n), dtype=np.int64)
        weights[start : start + k] = np.bincount(
            (selected + n * np.arange(k)[:, None]).ravel(), minlength=k * n
        ).reshape(k, n)
    check(np.all(weights.sum(axis=1) == n), "resampled group count")
    return weights


def _identities(ns):
    """The final axis holds total time alone or all five timing fields."""
    if ns.shape[-1] == len(FIELDS):
        check(
            np.array_equal(ns[..., 0] + ns[..., 1], ns[..., 3])
            and np.array_equal(ns[..., 3] + ns[..., 2], ns[..., 4]),
            "time decomposition mismatch",
        )


def summarize(grid, groups, keep, weights, full_only=False):
    """Weight two repeats per question and preserve each retained group size."""
    names = sorted(set(groups.values()))
    check(len(names) == weights.shape[1] and groups.keys() == grid.keys(), "groups")
    index = {g: j for j, g in enumerate(names)}
    group_ids = [index[groups[u]] for u in keep]
    n_groups = len(set(group_ids))
    result = dict(
        n=len(keep),
        groups=n_groups,
        cases=digest(keep),
        valid_draws=0,
        methods={},
        pairs={},
    )
    if not keep:
        return result
    fields = ("full",) if full_only else FIELDS
    trials = [[grid[u][k] for k in SLOTS] for u in keep]
    largest = max(x.ns for six in trials for x in six)
    bound = 2 * largest * max(Counter(group_ids).values()) * len(names)
    check(bound <= np.iinfo(np.int64).max, "nanosecond sum overflow risk")
    times = np.asarray(
        [[x.times(full_only) for x in six] for six in trials], dtype=np.int64
    )
    _identities(times)
    # Sum repeats and then questions in each component. The last column
    # counts the assignments of one method in that component.
    per_question = times.reshape(len(keep), len(METHODS), 2, len(fields)).sum(axis=2)
    totals = np.zeros((len(names), len(fields) * len(METHODS) + 1), dtype=np.int64)
    np.add.at(totals[:, :-1], group_ids, per_question.reshape(len(keep), -1))
    np.add.at(totals[:, -1], group_ids, 2)
    sums = weights @ totals
    sums = sums[sums[:, -1] > 0]
    result["valid_draws"] = len(sums)
    summed = sums[:, :-1].reshape(len(sums), len(METHODS), len(fields))
    _identities(summed)
    points = per_question.sum(axis=0)
    for i, method in enumerate(METHODS):
        result["methods"][method] = dict(
            zip(fields, (points[i] / (2e6 * len(keep))).tolist(), strict=True)
        )
    for i, j in ((0, 1), (1, 2)):
        saved = points[i] - points[j]
        samples = summed[:, i] - summed[:, j]
        _identities(saved)
        _identities(samples)
        estimates = samples / (sums[:, -1:] * 1e6)
        ci = None
        if n_groups >= 2 and len(sums):
            ci = np.quantile(estimates, [0.025, 0.975], axis=0, method="linear")
        result["pairs"][METHODS[i] + "__" + METHODS[j]] = {
            k: {
                "saved_ms": int(saved[t]) / (2e6 * len(keep)),
                "ci": None if ci is None else ci[:, t].tolist(),
            }
            for t, k in enumerate(fields)
        }
    return result


def _detail(model, uid, group, key, trial, reason):
    method, rep = key
    item = dict(
        model=model,
        id=uid,
        group=group,
        method=method,
        rep=rep,
        ns=trial.ns,
        ids_sha=digest(trial.ids),
        status=trial.status,
        selection=reason,
        zero=trial.zero,
    )
    for label, mark in (("open", trial.opening), ("close", trial.closing)):
        for field in ("char", "token", "step", "ns", "shared"):
            item[label + "_" + field] = getattr(mark, field, None)
    return item


def _tokenizer(path, meta):
    data = path.read_bytes()
    key = meta["files"]["target/tokenizer.json"]
    check(
        len(data) == key["bytes"] and sha256(data).hexdigest() == key["sha256"],
        "tokenizer changed",
        path,
    )
    return tokenizers.Tokenizer.from_buffer(data)


def _collect(model, raw, tok_path, pin, info, cut, guard):
    """Read accepted BFCL blocks without consulting answer keys or scores."""
    _, features, plan, meta = inputs(model)
    tok = _tokenizer(tok_path, meta)
    grid = defaultdict(dict)
    stamps = []
    for b in plan:
        if b["suite"] != "bfcl":
            continue
        loc = folder(raw, b)
        attempt = committed(loc, b, pin)
        check(attempt, "accepted block missing", loc)
        start, end = read(attempt / "begin.json"), read(attempt / "end.json")
        check(
            start["machine"] == info["models"][model]["pilots"]["pair"]["environment"]
            and start["model"] == model
            and start["pin"] == pin
            and start["phase"] == b["phase"]
            and start["number"] == b["number"]
            and start["block"] == digest(b)
            and start["guard"] == (guard if b["phase"] else None),
            "block metadata mismatch",
            loc,
        )
        t0 = datetime.fromisoformat(start["before"]["utc"])
        t1 = datetime.fromisoformat(end["after"]["utc"])
        check(
            datetime.fromisoformat(info["utc"]) <= t0 <= t1
            and (t1 < cut if b["phase"] == 0 else cut < t0),
            "block time mismatch",
            loc,
        )
        events = load_block(attempt / "events.jsonl.gz")
        check_block(events, b, features, meta)
        check(
            len(events) == end["events"]
            and sum(e["ns"] for e in events) <= end["wall"] * 1e9,
            "assignment count or time",
            loc,
        )
        stamps.append([model, b["number"], sha(attempt / "accepted.json")])
        cache = {}
        for e in events:
            if e["method"] in METHODS:
                pair = grid[e["id"]]
                key = (e["method"], e["rep"])
                check(key not in pair, "duplicate assignment")
                pair[key] = timing(tok, e, meta["eos"], cache)
    check(len(grid) == COUNTS["bfcl"] and len(stamps) == 55, "incomplete BFCL")
    return grid, stamps


def run(raw, decode_root, tokenizers_dir=None, with_rows=False):
    check(tokenizers.__version__ == VERSION, "tokenizers version")
    pin = verify()
    guard = check_seal()
    info = read(PIN)
    cut = datetime.fromisoformat(read(ROOT / "prep/forecast.json")["utc"])
    groups = {u: t.group for u, t in layout().items() if t.suite == "bfcl"}
    check(len(groups) == 658 and len(set(groups.values())) == 550, "BFCL composition")
    weights = _draws(550)
    output = dict(
        pin=pin,
        forecast=guard,
        code=sha(__file__),
        protocol=sha(PROTOCOL),
        seed=SEED,
        draws=DRAWS,
        groups=550,
        results={},
    )
    details, stamps = [], []
    for model in MODELS:
        tok_path = (
            tokenizers_dir / model if tokenizers_dir else paths(model, decode_root)[0]
        ) / "tokenizer.json"
        grid, refs = _collect(model, raw, tok_path, pin, info, cut, guard)
        stamps.extend(refs)
        coverage, reasons, selected = cohorts(grid)
        slices = {
            name: summarize(grid, groups, ids, weights, name == "all")
            for name, ids in selected.items()
        }
        output["results"][model] = dict(coverage=coverage, **slices)
        if with_rows:
            details.extend(
                _detail(model, u, groups[u], k, grid[u][k], reasons[u])
                for u in sorted(grid)
                for k in SLOTS
            )
    output["blocks"] = digest(stamps)
    check(verify() == pin and check_seal() == guard, "ledger changed")
    return output, details


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=ROOT / "raw")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--decode-root", type=Path, default=CACHE)
    src.add_argument("--tokenizers", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "derived/spans.json")
    p.add_argument("--rows", type=Path)
    args = p.parse_args(argv)
    check(
        not args.out.exists()
        and (
            args.rows is None
            or (not args.rows.exists() and args.rows.resolve() != args.out.resolve())
        ),
        "choose new output paths",
    )
    result, details = run(
        args.raw, args.decode_root, args.tokenizers, args.rows is not None
    )
    if args.rows is not None:
        write(args.rows, details, lines=True)
        result["rows_sha256"] = sha(args.rows)
    write(args.out, result)
    print("Completed", args.out, sha(args.out))


if __name__ == "__main__":
    main()
