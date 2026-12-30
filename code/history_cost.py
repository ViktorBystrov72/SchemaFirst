"""One-off cost of deriving a deployment decision on an idle measurement host.

The history and length selectors receive only the token records below. Timing
controls are evaluated separately. No generated output is stored in a report.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median
import gc
import platform

import numpy as np

from assets import ROOT, SUITES, check, read, sha, utc, write
from cases import digest
from choice_cost import plans, paired_durations, timed, classify
from history_policy import Observation, choose_from_history
from ledger import verify
from secondary import validate
from completed import measurement_host
from history_inputs import baseline, bindings
from predict import layout
from run import check_seal
from verify import check_block, committed, folder, inputs, load_block


MODELS = ("g4_12", "g4_31", "llama_8")
PROTOCOL = ROOT / "protocol/history.md"
SELECTORS = ("history", "length", "timed8", "timed32")
REPEATS = 50


def integrity():
    pin, guard = verify(), check_seal()
    validate(pin)
    return pin, guard


def head(event, feature):
    """Export a restricted record. Later output beyond the hint never enters L."""
    check(event["method"] == "dflash", "history must use DFlash")
    offer = tuple(feature["schema"])
    log = event["log"]
    check(log[0][0] == "prefill" and (len(log) == 1 or log[1][0] == "dflash"), "D path")
    return Observation(
        offer,
        tuple(event["ids"][: len(offer)]),
        log[1][3] if len(log) > 1 else 0,
    )


def sample_logs(raw, pin, guard, *, artificial=False):
    """Verify raw data, then keep only the prespecified D observations."""
    histories = {}
    seals = []
    for m in MODELS:
        _, features, plan, meta = inputs(m)
        for block in plan:
            attempt = committed(folder(raw, block), block, pin)
            check(attempt is not None and block["phase"] == 1, "missing holdout", m)
            start = read(attempt / "begin.json")
            check(
                start["guard"] == guard
                and start["pin"] == pin
                and start["block"] == digest(block)
                and bool(start.get("synthetic")) == artificial,
                "history block",
            )
            events = load_block(attempt / "events.jsonl.gz")
            check_block(events, block, features, meta)
            seals.append(sha(attempt / "accepted.json"))
            for event in events:
                check(
                    bool(event.get("synthetic")) == artificial, "mixed history sources"
                )
                if event["method"] != "dflash":
                    continue
                uid = event["id"]
                key = (m, uid, event["rep"])
                check(key not in histories, "duplicate observation", key)
                histories[key] = head(event, features[uid])
    check(len(histories) == 5964 and len(seals) == 249, "history coverage")
    return histories, digest(seals)


def short_rule(sample):
    return choose_from_history(sample, length_only=True)


def by_latency(observations):
    return sum(observations[0]) > sum(observations[1])


RULES = {
    "history": choose_from_history,
    "length": short_rule,
    "timed8": by_latency,
    "timed32": by_latency,
}


def log_decisions(examples):
    """The log-only rule has no handle on measured S streams or clocks."""
    signal = sum(x.matches() - x.accepted for x in examples if x.eligible)
    length = sum(len(x.proposal) - 1 - x.accepted for x in examples if x.eligible)
    eligible = sum(x.eligible for x in examples)
    h = choose_from_history(examples)
    k = short_rule(examples)
    check(
        h == (eligible > 0 and signal >= 0)
        and k == (eligible > 0 and length >= 0)
        and signal <= length
        and (not h or k),
        "invalid nested decisions",
    )
    return dict(eligible=eligible, signal=signal, potential=length, history=h, length=k)


def isolate(histories, design, cases):
    """Cross-fit using just the first D run from each of eight other groups."""
    decisions = {}
    for model in MODELS:
        for suite in SUITES:
            for fold, lists in enumerate(design[suite]):
                for i, sample in enumerate(lists):
                    check(
                        len(sample) == 8
                        and len({cases[u].group for u in sample}) == 8
                        and all(
                            cases[u].suite == suite and cases[u].fold != fold
                            for u in sample
                        ),
                        "pilot overlap",
                    )
                    data = tuple(histories[model, u, 0] for u in sample)
                    decisions[model, suite, fold, i] = log_decisions(data)
    check(len(decisions) == 24 * 4 * 101, "incomplete log choices")
    return decisions


def decision_pin(decisions):
    return digest([(*key, value) for key, value in sorted(decisions.items())])


def pilot_durations(times, m, sample, long):
    count, reps = (8, 2) if long else (4, 1)
    return tuple(
        tuple(times[m, u, r, method] for u in sample[:count] for r in range(reps))
        for method in ("dflash", "schema")
    )


def records(histories, decisions, design, times):
    orders = defaultdict(list)
    expected = defaultdict(list)
    for model in MODELS:
        for suite in SUITES:
            for fold, lists in enumerate(design[suite]):
                saved = decisions[model, suite, fold, 0]
                sample = lists[0]
                examples = tuple(histories[model, u, 0] for u in sample)
                for method in ("history", "length"):
                    orders[method].append(examples)
                    expected[method].append(saved[method])
                for method in ("timed8", "timed32"):
                    data = pilot_durations(times, model, sample, method == "timed32")
                    orders[method].append(data)
                    expected[method].append(
                        sum(d - s for d, s in zip(*data, strict=True)) > 0
                    )
    check(
        all(len(orders[k]) == len(expected[k]) == 96 for k in SELECTORS), "setup cases"
    )
    return orders, expected


def describe(costs):
    check(set(costs) == set(SELECTORS), "setup methods")
    result = {}
    for method in SELECTORS:
        times = costs[method]
        check(
            len(times) == REPEATS and all(type(x) is int and x > 0 for x in times),
            "setup timing",
        )
        v = [x / 96 for x in times]
        lo, hi = np.quantile(v, [0.05, 0.95], method="linear")
        result[method] = dict(
            median=median(v), ns=round(median(v)), p05=float(lo), p95=float(hi)
        )
    return result


def measure_cases(orders, expected):
    for _ in range(2):
        for name in SELECTORS:
            check(classify(RULES[name], orders[name]) == expected[name], "warmup", name)
    loops = defaultdict(list)
    gc.collect()
    first = utc()
    for i in range(REPEATS):
        for name in SELECTORS if i % 2 == 0 else reversed(SELECTORS):
            result, elapsed = timed(RULES[name], orders[name])
            check(result == expected[name], "decision changed", name, i)
            loops[name].append(elapsed)
    return dict(
        first=first,
        last=utc(),
        n=96,
        loops=REPEATS,
        decisions=digest(expected),
        loop_ns=dict(loops),
        setup_ns=describe(loops),
    )


def measure(source, out, cost, calibration):
    check(not out.exists() and not out.is_symlink(), "use a new destination")
    cpu = measurement_host(source)
    pin, guard = integrity()
    histories, blocks = sample_logs(ROOT / "raw", pin, guard)
    design, cases = plans(), layout()
    decisions = isolate(histories, design, cases)
    token = decision_pin(decisions)
    times = paired_durations(source, cases)
    orders, expected = records(histories, decisions, design, times)
    forecasts = ROOT / "output/prediction/predictions.jsonl"
    earlier, _, _, links = baseline(source, forecasts, cost, calibration, False)
    check(
        cpu == earlier["hardware"]
        and datetime.fromisoformat(earlier["last"]) < datetime.fromisoformat(utc()),
        "incompatible selection cost",
    )
    doc = measure_cases(orders, expected)
    check(
        cpu == measurement_host(source)
        and (pin, guard) == integrity()
        and decision_pin(decisions) == token
        and links == bindings(source, forecasts, cost, calibration),
        "inputs changed during setup timing",
    )
    check(
        earlier["inputs"] == sha(source)
        and datetime.fromisoformat(earlier["last"])
        < datetime.fromisoformat(doc["first"]),
        "ordering of CPU measurements",
    )
    write(
        out,
        dict(
            hardware=cpu,
            baseline=links,
            decoder="none",
            python=platform.python_version(),
            system=platform.platform(),
            source=sha(source),
            selector=sha(ROOT / "code/history_policy.py"),
            measurement=sha(Path(__file__)),
            protocol=sha(PROTOCOL),
            blocks=blocks,
            choices=token,
            **doc,
        ),
    )
    print(doc["setup_ns"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--rows", type=Path, required=True, help="Completed replay table")
    p.add_argument("--measure", type=Path, required=True)
    p.add_argument("--cost", type=Path, default=ROOT / "prep/choice-cost.json")
    p.add_argument(
        "--calibration", type=Path, default=ROOT / "output/calibration/calibration.json"
    )
    args = p.parse_args()
    measure(args.rows, args.measure, args.cost, args.calibration)
