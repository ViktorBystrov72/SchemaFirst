"""First D and S verifications and the time to reach identical output IDs."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime
from itertools import accumulate
from pathlib import Path

from assets import MODELS, ROOT, SUITES, check, compact, read, rows, sha
from cases import COUNTS, digest
from extract import summary
from ledger import PIN, verify
from run import check_seal
from secondary import validate
from verify import check_block, committed, folder, inputs, load_block


PROTOCOL = Path(__file__).resolve().parents[1] / "protocol/progress.md"
CLASSES = ("lt", "eq", "gt")
EXCLUSIONS = ("different_anchor", "stop", "fallback")
MS = 1_000_000


def position(event, p):
    """Return the step, cumulative position and time. Positions start at one."""
    check(type(p) is int and p > 0, "invalid position", p)
    end = 0
    for step, entry in enumerate(event["log"], 1):
        end += entry[4]
        if end >= p:
            return step, end, entry[-1]
    return None


def first_check(event):
    """Count accepted candidates and actual emissions, including any accepted EOS."""
    log = event["log"]
    check(log[0][0] == "prefill" and log[0][4] == 1, "missing anchor")
    if len(log) == 1:
        check(event["done"] and len(event["ids"]) == 1, "stop without EOS")
        return None, 0, False
    _, offer, leaders, hits, issued, _, stamp = log[1]
    terminal = event["done"] and len(log) == 2
    check(
        0 <= hits <= len(offer)
        and 0 < issued <= len(offer) + 1
        and issued <= len(event["ids"]) - 1
        and (not terminal or issued == len(event["ids"]) - 1)
        and event["ids"][1 : issued + 1] == leaders[:issued]
        and leaders[:hits] == offer[:hits]
        and log[0][-1] < stamp <= event["ns"],
        "first verification boundary",
    )
    accepted_eos = (
        terminal and issued <= len(offer) and leaders[issued - 1] == offer[issued - 1]
    )
    check(
        issued == hits + 1 - int(accepted_eos)
        and (hits == len(offer) or accepted_eos or leaders[hits] != offer[hits]),
        "incorrect emission at an accepted EOS or correction",
    )
    return hits, issued, accepted_eos


def decompose(k, a_d, a_s):
    check(0 <= a_s <= k and a_d >= 0, "invalid match count")
    room, beyond, loss = max(k - a_d, 0), max(a_d - k, 0), k - a_s
    gain = a_s - a_d
    check(gain == room - beyond - loss, "acceptance decomposition")
    return dict(room=room, beyond=beyond, loss=loss, gain=gain)


def subsequent(d, s):
    """Both branches reached the same cumulative length after the first check."""

    def tail(event):
        extra = event["log"][2:]
        check(all(t[0] == "dflash" for t in extra), "expected DFlash continuation")
        return list(accumulate(t[4] for t in extra)), [t[1] for t in extra]

    left, offers_d = tail(d)
    right, offers_s = tail(s)
    return dict(
        nonempty=bool(left or right),
        same_boundaries=left == right,
        same_offers=offers_d == offers_s,
        same_both=left == right and offers_d == offers_s,
    )


def pair(d, s):
    """One task and repeat. The events already passed verify.check_block."""
    check(
        d["method"] == "dflash"
        and s["method"] == "schema"
        and all(
            d[k] == s[k] for k in ("model", "suite", "id", "rep", "block", "prompt_sha")
        ),
        "misaligned pair",
    )
    k = len(s["hint"]) - 1
    check(1 <= k < s["block"] and s["prefix_len"] == k + 1, "proposal width")
    a_d, n_d, eos_d = first_check(d)
    a_s, n_s, eos_s = first_check(s)
    check(a_d is None or d["log"][1][0] == "dflash", "D branch")
    applied = a_s is not None and s["ids"][0] == s["hint"][0]
    if a_s is not None:
        check(
            s["log"][1][0] == ("schema" if applied else "dflash")
            and (not applied or s["log"][1][1] == s["hint"][1:]),
            "S branch",
        )
    if d["ids"][0] != s["ids"][0]:
        state = "different_anchor"
    elif a_d is None or a_s is None:
        state = "stop"
    elif not applied:
        state = "fallback"
    else:
        state = "lt" if a_d < k else "gt" if a_d > k else "eq"

    same = d["ids"] == s["ids"]
    output = dict(
        id=d["id"],
        rep=d["rep"],
        state=state,
        k=k,
        same_ids=same,
        ns_d=d["ns"],
        ns_s=s["ns"],
        rounds_d=len(d["log"]),
        rounds_s=len(s["log"]),
        a_d=a_d,
        a_s=a_s if applied else None,
        offered_d=len(d["log"][1][1]) if a_d is not None else 0,
        issued_d=n_d,
        issued_s=n_s,
        accepted_eos_d=eos_d,
        accepted_eos_s=eos_s,
    )
    if state in EXCLUSIONS:
        return output
    output.update(decompose(k, a_d, a_s))
    if not same:
        return output

    # Measure the output length and first step time separately for D and S.
    output["prefill"] = [e["log"][0][-1] for e in (d, s)]
    output["first"] = [e["log"][1][-1] for e in (d, s)]
    output["check"] = [e["log"][1][-1] - e["log"][0][-1] for e in (d, s)]
    for label, p in (("k1", k + 1), ("k2", k + 2), ("star", 1 + max(n_d, n_s))):
        left, right = position(d, p), position(s, p)
        if left is None or right is None:
            check(p > len(d["ids"]) and label != "star", "missing step")
            continue
        output[label] = dict(
            p=p,
            step_d=left[0],
            step_s=right[0],
            extra_d=left[1] - p,
            extra_s=right[1] - p,
            ns_d=left[2],
            ns_s=right[2],
        )
    star = output["star"]
    output["after"] = [d["ns"] - star["ns_d"], s["ns"] - star["ns_s"]]
    check(
        min(output["after"]) >= 0
        and star["ns_d"] - star["ns_s"] + output["after"][0] - output["after"][1]
        == d["ns"] - s["ns"],
        "timing decomposition at the common position",
    )
    if n_d == n_s:
        output["tail"] = subsequent(d, s)
    return output


def rate(n, denominator):
    return dict(
        n=n, denominator=denominator, share=n / denominator if denominator else None
    )


def durations(values):
    n = len(values)
    d, s = (sum(v[i] for v in values) for i in (0, 1))
    return dict(
        n=n,
        sum_ns_d=d,
        sum_ns_s=s,
        saved_ns=d - s,
        ms_d=d / (MS * n) if n else None,
        ms_s=s / (MS * n) if n else None,
        saved_ms=(d - s) / (MS * n) if n else None,
    )


def average(total, n):
    return dict(total=total, mean=total / n if n else None)


def overall(data):
    n = len(data)
    saved = [r["ns_d"] - r["ns_s"] for r in data]
    return dict(
        **durations([(r["ns_d"], r["ns_s"]) for r in data]),
        same_ids=rate(sum(r["same_ids"] for r in data), n),
        faster=rate(sum(x > 0 for x in saved), n),
        slower=rate(sum(x < 0 for x in saved), n),
        saved_rounds=average(sum(r["rounds_d"] - r["rounds_s"] for r in data), n),
    )


def milestone(data, key):
    points = [r[key] for r in data if key in r]
    n = len(points)
    stats = durations([(p["ns_d"], p["ns_s"]) for p in points])
    stats["coverage"] = rate(n, len(data))
    for field in ("p", "step_d", "step_s", "extra_d", "extra_s"):
        stats[field] = average(sum(p[field] for p in points), n)
    for key in ("extra_d", "extra_s"):
        stats["exact_" + key[-1]] = rate(sum(p[key] == 0 for p in points), n)
    stats["same_end"] = rate(sum(p["extra_d"] == p["extra_s"] for p in points), n)
    return stats


def tail_rates(tails):
    return {
        field: rate(sum(t[field] for t in tails), len(tails))
        for field in ("same_boundaries", "same_offers", "same_both")
    }


def timing(data):
    """Only pairs with an actual S check and matching IDs have timing milestones."""
    same = [r for r in data if r["same_ids"]]
    result = dict(coverage=rate(len(same), len(data)), full=overall(same))
    for key in ("prefill", "first", "check", "after"):
        result[key] = durations([r[key] for r in same])
    for key in ("k1", "k2", "star"):
        result[key] = milestone(same, key)
    for key in ("sum_ns_d", "sum_ns_s", "saved_ns"):
        check(
            result["star"][key] + result["after"][key] == result["full"][key]
            and result["prefill"][key] + result["check"][key] == result["first"][key],
            "time totals on this subset",
        )
    tails = [r["tail"] for r in same if "tail" in r]
    nonempty = [t for t in tails if t["nonempty"]]
    result["tail"] = dict(
        equal_first_end=rate(len(tails), len(same)),
        all=tail_rates(tails),
        nonempty=tail_rates(nonempty),
    )
    return result


def applied_summary(data):
    n = len(data)
    steps = (
        "k",
        "a_d",
        "a_s",
        "room",
        "beyond",
        "loss",
        "gain",
        "issued_d",
        "issued_s",
    )
    sums = {k: sum(r[k] for r in data) for k in steps}
    check(
        sums["gain"]
        == sums["a_s"] - sums["a_d"]
        == sums["room"] - sums["beyond"] - sums["loss"],
        "total acceptance decomposition",
    )
    return dict(
        full=overall(data),
        mechanism={k: average(v, n) for k, v in sums.items()},
        accepted_d=rate(sums["a_d"], sum(r["offered_d"] for r in data)),
        accepted_s=rate(sums["a_s"], sums["k"]),
        full_acceptance=rate(sum(r["a_s"] == r["k"] for r in data), n),
        same_accepted=rate(sum(r["a_s"] == r["a_d"] for r in data), n),
        same_issued=rate(sum(r["issued_d"] == r["issued_s"] for r in data), n),
        accepted_eos_d=rate(sum(r["accepted_eos_d"] for r in data), n),
        accepted_eos_s=rate(sum(r["accepted_eos_s"] for r in data), n),
        timing=timing(data),
    )


def cell(records):
    """Count pairs. Inclusion of one repeat is independent of the other."""
    data = sorted(records, key=lambda r: (r["id"], r["rep"]))
    n = len(data)
    keys = {(r["id"], r["rep"]) for r in data}
    check(
        n == len(keys)
        and all(rep in (0, 1) and (i, 1 - rep) in keys for i, rep in keys),
        "missing or duplicate assignment",
    )
    groups = {
        key: [r for r in data if r["state"] == key] for key in (*EXCLUSIONS, *CLASSES)
    }
    check(sum(map(len, groups.values())) == n, "unknown category")
    applied = [r for r in data if r["state"] in CLASSES]
    coverage = {key: rate(len(v), n) for key, v in groups.items()}
    coverage["applied"] = rate(len(applied), n)
    coverage["timing"] = rate(sum(r["same_ids"] for r in applied), n)
    return dict(
        questions=len({r["id"] for r in data}),
        coverage=coverage,
        all=overall(data),
        exclusions={k: overall(groups[k]) for k in EXCLUSIONS},
        applied=applied_summary(applied),
        class_share={k: rate(len(groups[k]), len(applied)) for k in CLASSES},
        by_ad={k: applied_summary(groups[k]) for k in CLASSES},
        pairs=data,
    )


def identity(row):
    return row["model"], row["id"], row["rep"], row["method"]


def checked_pairs(events, features, index):
    """Check controls against the table too, even though we estimate only D and S."""
    pending = defaultdict(dict)
    for event in events:
        uid, rep, method = event["id"], event["rep"], event["method"]
        key = identity(event)
        check(key in index, "duplicate assignment or missing row", key)
        record = index.pop(key)
        expected = summary(event, features[uid])
        expected["done"] = event["done"]
        check(
            all(record[k] == v for k, v in expected.items()),
            "table mismatch",
            key,
        )
        if method in ("dflash", "schema"):
            pending[uid, rep][method] = event
    for entry in pending.values():
        check(len(entry) == 2, "incomplete pair")
        yield pair(entry["dflash"], entry["schema"])


def analyze(raw, source):
    """Recompute after sealing the forecast. Keep previously saved results intact."""
    pin, guard = verify(), check_seal()
    frozen = read(PIN)
    forecast = read(ROOT / "prep/forecast.json")
    cut = datetime.fromisoformat(forecast["utc"])
    validate(pin)
    secondary = read(ROOT / "prep/secondary.json")
    check(
        secondary["frozen"] == pin
        and datetime.fromisoformat(secondary["utc"]) < cut
        and all(sha(ROOT / f) == h for f, h in secondary["files"].items()),
        "supplementary protocol mismatch",
    )
    source_hash = sha(source)
    index = {}
    for row in rows(source):
        key = identity(row)
        check(key not in index, "duplicate row", key)
        index[key] = row
    count = len(index)
    check(count == 63616, "incomplete table")
    periods, stamps, models = [], set(), {}
    origins = set()
    for model in MODELS:
        _, features, plan, meta = inputs(model)
        machine = frozen["models"][model]["pilots"]["pair"]["environment"]
        records = defaultdict(list)
        for block in plan:
            loc = folder(raw, block)
            attempt = committed(loc, block, pin)
            check(attempt, "missing block", loc)
            stamps.add(attempt / "accepted.json")
            begin, end = read(attempt / "begin.json"), read(attempt / "end.json")
            check(
                begin["model"] == model
                and begin["number"] == block["number"]
                and begin["phase"] == block["phase"]
                and begin["block"] == digest(block)
                and begin["machine"] == machine
                and begin["pin"] == pin
                and begin["guard"] == (guard if block["phase"] else None),
                "block identity",
                loc,
            )
            before, after = begin["before"], end["after"]
            t0, t1 = (datetime.fromisoformat(t["utc"]) for t in (before, after))
            check(
                datetime.fromisoformat(frozen["utc"]) <= t0 <= t1
                and (cut < t0 if block["phase"] else t1 < cut)
                and all("AC Power" in t["power"] for t in (before, after)),
                "time or power",
                loc,
            )
            periods.append((t0, t1))
            events = load_block(attempt / "events.jsonl.gz")
            check_block(events, block, features, meta)
            check(
                len(events) == end["events"]
                and sum(e["ns"] for e in events) <= end["wall"] * 1e9,
                "assignment count or duration",
                loc,
            )
            origins.update(e.get("synthetic", False) for e in (begin, end, *events))
            records[block["suite"]].extend(checked_pairs(events, features, index))
        models[model] = {}
        for suite in SUITES:
            check(
                len(records[suite]) == 2 * COUNTS[suite],
                "incomplete coverage",
                model,
                suite,
            )
            models[model][suite] = cell(records[suite])
    periods.sort()
    check(
        len(periods) == len(stamps) == 664
        and not index
        and len(origins) == 1
        and all(a[1] < b[0] for a, b in zip(periods, periods[1:]))
        and stamps == set(raw.glob("*/block-*/try-*/accepted.json"))
        and source_hash == sha(source),
        "block coverage, provenance or overlap",
    )
    return dict(
        source=source_hash,
        protocol=sha(PROTOCOL),
        pin=pin,
        forecast=guard,
        synthetic=origins.pop(),
        blocks=len(stamps),
        rows=count,
        pairs=count // 4,
        models=models,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "raw")
    parser.add_argument("--rows", type=Path, default=ROOT / "derived/rows.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(not args.out.exists(), "choose a new output path")
    result = analyze(args.raw, args.rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(compact(result) + "\n")
    print(result["blocks"], result["pairs"], sha(args.out))


if __name__ == "__main__":
    main()
