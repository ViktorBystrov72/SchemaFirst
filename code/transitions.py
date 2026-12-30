"""Change model size with the same input and SchemaFirst proposal."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from itertools import combinations, product
import math
from pathlib import Path

import tokenizers

from assets import MODELS, ROOT, SUITES, check, paths, read, rows, sha, write
from cases import COUNTS, digest
from decode_audit import VERSION, check_text
from extract import summary
from ledger import PIN, verify
from plan import methods
from predict import FAMILIES
from quality import load_answers, score
from run import check_seal
from secondary import validate
from verify import check_block, committed, folder, inputs, load_block


PAIRS = tuple(pair for models in FAMILIES.values() for pair in combinations(models, 2))
STATES = ("lt", "eq", "gt")
PROTOCOL = ROOT / "protocol/progress.md"


@dataclass(frozen=True, slots=True)
class Output:
    ids: list[int]
    done: bool
    text: str
    action: str
    first: str
    accepted: int
    ns: int
    rounds: int

    @property
    def body(self):
        return self.ids[:-1] if self.done else self.ids


def state(record, k):
    """Apply exclusions in order before comparing A_D with K."""
    d, s = record["dflash"], record["schema"]
    if d.ids[0] != s.ids[0]:
        return "anchor_mismatch"
    if d.first == "stop" or s.first == "stop":
        return "anchor_stop"
    check(d.first == "dflash", "first D check")
    if s.first == "dflash":
        return "fallback"
    check(s.first == "schema" and 0 <= s.accepted <= k, "first S check")
    return "lt" if d.accepted < k else "eq" if d.accepted == k else "gt"


def common_k(left, right):
    """The log represents input IDs by digest and length."""
    for field in (
        "id",
        "suite",
        "prompt_sha",
        "prompt_len",
        "block",
        "schema",
        "prefix_len",
    ):
        check(left[field] == right[field], "input mismatch", field, left["id"])
    k = len(left["schema"]) - 1
    check(0 < k < left["block"] and k + 1 == left["prefix_len"], "K", left["id"])
    return k


def ratio(n, total):
    return n / total if total else None


def agreement(pairs):
    """Compare outputs after checking EOS with each model’s decoder."""
    total = len(pairs)
    ids = body = text = parsed = action = 0
    for a, b in pairs:
        ids += a.ids == b.ids
        body += a.body == b.body
        text += a.text == b.text
        if a.action and b.action:
            parsed += 1
            action += a.action == b.action
    return dict(
        n=total,
        same_ids=ids,
        same_ids_share=ratio(ids, total),
        same_without_eos=body,
        same_without_eos_share=ratio(body, total),
        same_text=text,
        same_text_share=ratio(text, total),
        both_parsed=parsed,
        both_parsed_share=ratio(parsed, total),
        same_action=action,
        same_action_share_of_parsed=ratio(action, parsed),
        same_action_share_of_all=ratio(action, total),
    )


def savings(record):
    d, s = record["dflash"], record["schema"]
    return d.ns - s.ns, d.rounds - s.rounds


def cell(keys, values, total):
    """Order sizes from smaller to larger. All contributions share a denominator."""
    n = len(keys)
    result = dict(n=n, share=n / total)
    for i, unit, scale in ((0, "ms", 1_000_000), (1, "rounds", 1)):
        a = sum(values[key][0][i] for key in keys)
        b = sum(values[key][1][i] for key in keys)
        result[unit] = dict(
            smaller=ratio(a, scale * n),
            larger=ratio(b, scale * n),
            difference=ratio(b - a, scale * n),
            contribution=(b - a) / (scale * total),
            **{("sum_difference_ns" if i == 0 else "sum_difference_rounds"): b - a},
        )
    return result


def opposition(ids, values, index):
    """Count both directions on the same tasks after reversing the execution order."""

    def direction(a, b):
        if a > 0 > b:
            return "smaller_S_larger_D"
        if a < 0 < b:
            return "smaller_D_larger_S"
        return None

    result = {}
    for label in ("smaller_S_larger_D", "smaller_D_larger_S"):
        per_rep = [set(), set()]
        pooled = set()
        for uid in ids:
            pairs = [[v[index] for v in values[uid, r]] for r in (0, 1)]
            for r, pair in enumerate(pairs):
                if direction(*pair) == label:
                    per_rep[r].add(uid)
            if direction(*(sum(x) for x in zip(*pairs, strict=True))) == label:
                pooled.add(uid)
        stable = per_rep[0] & per_rep[1]
        check(stable <= pooled, "stable opposition")
        result[label] = dict(
            rep0=len(per_rep[0]),
            rep1=len(per_rep[1]),
            pooled=len(pooled),
            stable=len(stable),
            stable_share=len(stable) / len(ids),
            stable_ids=sorted(stable),
        )
    stable = sum(v["stable"] for v in result.values())
    return dict(
        questions=len(ids),
        stable=stable,
        stable_share=stable / len(ids),
        directions=result,
    )


def matrix(smaller, larger, features, suite, n):
    """Each observation pairs a task and a repeat. Unclassified records still contribute."""
    ids = sorted({uid for uid, _ in smaller})
    keys = list(product(ids, (0, 1)))
    check(
        len(ids) == n > 0 and set(keys) == smaller.keys() == larger.keys(),
        "paired grid",
    )
    k = {uid: common_k(features[0][uid], features[1][uid]) for uid in ids}
    check(all(features[0][uid]["suite"] == suite for uid in ids), "suite")
    values = {}
    groups = defaultdict(list)
    unavailable = []
    for key in keys:
        uid, rep = key
        a, b = smaller[key], larger[key]
        check(a.keys() == b.keys() == set(methods(suite)), "methods", uid)
        labels = (state(a, k[uid]), state(b, k[uid]))
        values[key] = (savings(a), savings(b))
        if all(label in STATES for label in labels):
            groups[labels].append(key)
        else:
            unavailable.append(
                dict(id=uid, rep=rep, smaller=labels[0], larger=labels[1])
            )

    def describe(subset):
        result = cell(subset, values, len(keys))
        result["agreement"] = {
            m: agreement([(smaller[key][m], larger[key][m]) for key in subset])
            for m in methods(suite)
        }
        return result

    grid = {x: {y: describe(groups[x, y]) for y in STATES} for x in STATES}
    missing = describe([(x["id"], x["rep"]) for x in unavailable])
    total = describe(keys)
    cells = [grid[x][y] for x, y in product(STATES, repeat=2)] + [missing]
    check(sum(c["n"] for c in cells) == len(keys), "transition denominator")
    for unit, exact in (
        ("ms", "sum_difference_ns"),
        ("rounds", "sum_difference_rounds"),
    ):
        check(
            sum(c[unit][exact] for c in cells) == total[unit][exact],
            "integer contributions",
        )
        check(
            math.isclose(
                math.fsum(c[unit]["contribution"] for c in cells),
                total[unit]["difference"],
                rel_tol=1e-12,
                abs_tol=1e-10,
            ),
            "contributions",
            unit,
        )
    return dict(
        questions=n,
        denominator=len(keys),
        k_questions={str(x): f for x, f in sorted(Counter(k.values()).items())},
        classified=len(keys) - missing["n"],
        total=total,
        matrix=grid,
        unavailable=dict(**missing, cases=unavailable),
        opposite_ms=opposition(ids, values, 0),
        opposite_rounds=opposition(ids, values, 1),
    )


def decoder(model, root, meta):
    """The pinned file defines the full ID mapping, including added tokens."""
    data = (paths(model, root)[0] / "tokenizer.json").read_bytes()
    fingerprint = sha256(data).hexdigest()
    check(
        dict(bytes=len(data), sha256=fingerprint)
        == meta["files"]["target/tokenizer.json"],
        "tokenizer mismatch",
        model,
    )
    tokenizer = tokenizers.Tokenizer.from_buffer(data)
    stops = meta["eos"]
    check(
        stops
        and len(set(stops)) == len(stops)
        and all(type(i) is int and tokenizer.id_to_token(i) is not None for i in stops),
        "EOS metadata",
        model,
    )
    return tokenizer, dict(sha256=fingerprint, eos=sorted(stops))


def checked_output(event, row, features, public, answers, tokenizer, stops):
    uid = event["id"]
    check_text(tokenizer, event, stops)
    rebuilt = summary(event, features[uid])
    rebuilt.update(score(public[uid], answers[uid], event["text"], event["done"]))
    check(
        row == rebuilt and all(type(row[k]) is type(v) for k, v in rebuilt.items()),
        "row drift",
        event["model"],
        uid,
        event["rep"],
        event["method"],
    )
    return Output(
        event["ids"],
        event["done"],
        event["text"],
        row["action"],
        row["first"],
        row["accepted"],
        row["ns"],
        row["rounds"],
    )


def collect(raw, source, decode_root):
    check(tokenizers.__version__ == VERSION, "tokenizers", VERSION)
    pin, guard = verify(), check_seal()
    active = read(PIN)
    cut = datetime.fromisoformat(read(ROOT / "prep/forecast.json")["utc"])
    validate(pin)
    secondary = read(ROOT / "prep/secondary.json")
    check(
        secondary["frozen"] == pin
        and datetime.fromisoformat(secondary["utc"]) < cut
        and all(sha(ROOT / f) == h for f, h in secondary["files"].items()),
        "additional protocol",
    )
    answers = load_answers()
    index = {}
    for row in rows(source):
        key = row["model"], row["id"], row["rep"], row["method"]
        check(key not in index, "duplicate row", key)
        index[key] = row
    check(len(index) == 63616, "missing rows")
    outputs, features, mappings = {}, {}, {}
    stamps = set()
    periods = []
    for model in MODELS:
        public, facts, plan, meta = inputs(model)
        tokenizer, mappings[model] = decoder(model, decode_root, meta)
        features[model] = facts
        outputs[model] = {s: defaultdict(dict) for s in SUITES}
        machine = active["models"][model]["pilots"]["pair"]["environment"]
        for block in plan:
            run = committed(folder(raw, block), block, pin)
            check(run, "missing block", model, block["number"])
            stamps.add(run / "accepted.json")
            start, end = read(run / "begin.json"), read(run / "end.json")
            check(
                start["machine"] == machine
                and start["guard"] == (guard if block["phase"] else None)
                and start["pin"] == pin
                and start["block"] == digest(block)
                and all(start[k] == block[k] for k in ("model", "number", "phase")),
                "block metadata",
                run,
            )
            before, after = start["before"], end["after"]
            t0, t1 = (datetime.fromisoformat(r["utc"]) for r in (before, after))
            check(
                all("AC Power" in r["power"] for r in (before, after))
                and datetime.fromisoformat(active["utc"]) <= t0 <= t1
                and (cut < t0 if block["phase"] else t1 < cut),
                "block chronology",
                run,
            )
            periods.append((t0, t1))
            events = load_block(run / "events.jsonl.gz")
            check_block(events, block, facts, meta)
            check(
                end["events"] == len(events)
                and sum(e["ns"] for e in events) <= end["wall"] * 1e9,
                "duration",
                run,
            )
            for event in events:
                uid, rep, method = event["id"], event["rep"], event["method"]
                key = model, uid, rep, method
                check(key in index, "unmatched event", key)
                outputs[model][event["suite"]][uid, rep][method] = checked_output(
                    event,
                    index.pop(key),
                    facts,
                    public,
                    answers,
                    tokenizer,
                    meta["eos"],
                )
    periods.sort()
    check(
        not index
        and len(periods) == 664
        and all(a[1] < b[0] for a, b in zip(periods, periods[1:])),
        "block coverage",
    )
    check(
        stamps == set(raw.glob("*/block-*/try-*/accepted.json")),
        "unexpected accepted blocks",
    )
    return outputs, features, mappings, pin, guard


def tables(outputs, features, mappings):
    result = {}
    for a, b in PAIRS:
        # Each decoder has checked the file bytes and its own EOS set.
        check(mappings[a]["sha256"] == mappings[b]["sha256"], "token mapping", a, b)
        result[f"{a}_to_{b}"] = dict(
            smaller=a,
            larger=b,
            suites={
                s: matrix(
                    outputs[a][s],
                    outputs[b][s],
                    (features[a], features[b]),
                    s,
                    COUNTS[s],
                )
                for s in SUITES
            },
        )
    return result


def main(raw, source, decode_root, dest):
    check(not dest.exists() and not dest.is_symlink(), "output exists", dest)
    source_hash, protocol_hash = sha(source), sha(PROTOCOL)
    data, features, mappings, pin, guard = collect(raw, source, decode_root)
    pairs = tables(data, features, mappings)
    check(
        source_hash == sha(source)
        and protocol_hash == sha(PROTOCOL)
        and pin == sha(PIN)
        and guard == check_seal(),
        "inputs changed",
    )
    write(
        dest,
        dict(
            source=source_hash,
            protocol=protocol_hash,
            pin=pin,
            guard=guard,
            tokenizers=VERSION,
            mappings=mappings,
            states=STATES,
            pairs=pairs,
        ),
    )
    print(len(pairs), "pairs", len(pairs) * len(SUITES), "tables", sha(dest))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=ROOT / "raw")
    cli.add_argument("--rows", type=Path, default=ROOT / "derived/rows.jsonl")
    cli.add_argument("--decode-root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    main(args.raw, args.rows, args.decode_root, args.out)
