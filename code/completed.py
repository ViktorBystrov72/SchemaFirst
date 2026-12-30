"""Require a complete local replay before timing or applying a selection rule."""

from datetime import datetime, timezone
import platform
import subprocess

from assets import ROOT, MODELS, check, read, rows, sha
from ledger import PIN, verify
from run import check_seal
from secondary import validate
from verify import committed, folder


def replay_files(analyses):
    return {
        "derived/rows.jsonl",
        "derived/full-blocks.jsonl",
        "derived/full-tokens.json",
        "derived/train.jsonl",
        "derived/train-blocks.jsonl",
        "derived/divergences.jsonl",
        "derived/span-rows.jsonl",
        "prediction/predictions.jsonl",
        "prediction/model.json",
        "prediction/SHA256SUMS",
        *(f"derived/{name}.json" for name in analyses),
    }


def accepted_blocks(pin, table):
    """Check the exact set of commitments that produced the replay."""
    records = {(r["model"], r["number"]): r for r in rows(table)}
    check(len(records) == 664 == sum(1 for _ in rows(table)), "block table")
    raw = ROOT / "raw"
    stamps = set()
    for block in rows(ROOT / "data/plan.jsonl"):
        attempt = committed(folder(raw, block), block, pin)
        check(attempt is not None, "missing accepted block")
        stamp = attempt / "accepted.json"
        entry = records.pop((block["model"], block["number"]))
        check(
            entry["attempt"] == attempt.name and entry["sha256"] == sha(stamp),
            "changed commitment",
        )
        stamps.add(stamp)
    check(
        not records and stamps == set(raw.glob("*/block-*/try-*/accepted.json")),
        "unexpected accepted blocks",
    )


def evidence(source, *, preview=False):
    from replay import ANALYSES

    pin, guard = verify(), check_seal()
    receipt = validate(pin)
    derived = source.parent
    root = derived.parent
    check(source == root / "derived/rows.jsonl", "use rows from a completed replay")
    replay = read(root / "replayed.json")
    check(
        replay["pin"] == pin
        and replay["forecast"] == guard
        and replay["secondary"] == receipt,
        "replay belongs to a different run",
    )
    required = replay_files(ANALYSES)
    files = replay["files"]
    check(required == files.keys(), "unexpected or incomplete replay")
    for name in required:
        check(files[name] == sha(root / name), "changed replay file", name)
    check(files["prediction/SHA256SUMS"] == guard, "unexpected replay forecast")
    for name in ("model.json", "predictions.jsonl"):
        check(
            files["prediction/" + name] == sha(ROOT / "output/prediction" / name),
            "forecast drift",
        )
    accepted_blocks(pin, derived / "full-blocks.jsonl")
    meta = read(derived / "traces.json")["meta"]
    steps = read(derived / "milestones.json")
    check(
        meta["blocks"] == steps["blocks"] == 664
        and steps["rows"] == 63616
        and steps["pairs"] == 15904
        and meta["pin"] == steps["pin"] == pin
        and meta["guard"] == steps["forecast"] == guard
        and meta["secondary"] == receipt
        and meta["source"]
        == steps["source"]
        == files["derived/rows.jsonl"]
        == read(derived / "effects.json")["source"],
        "inconsistent replay",
    )
    models = read(PIN)["models"]
    host = read(derived / "hardware.json")["environment"]
    check(
        all(
            models[m]["pilots"][role]["environment"] == host
            for m in MODELS
            for role in ("target", "pair")
        ),
        "pilot host mismatch",
    )
    check(
        steps["synthetic"] is preview and host.get("synthetic", False) is preview,
        "synthetic status mismatch",
    )
    return host, datetime.fromisoformat(meta["last"])


def measurement_host(source):
    host, last = evidence(source)
    check(last < datetime.now(timezone.utc), "acquisition clock is ahead")
    check(
        platform.system() == "Darwin" and platform.machine() == "arm64",
        "use the acquisition host",
    )
    hardware = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    memory = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
    check(
        hardware
        and hardware == host["hardware"]
        and memory == host["memory"]
        and platform.mac_ver()[0] == host["os"],
        "different acquisition host",
    )
    return hardware


def validate_cost(source, forecasts, record, preview):
    """Check the cost receipt on any CPU without timing either rule again."""
    host, last = evidence(source, preview=preview)
    expected = "SYNTHETIC ONLY" if preview else host["hardware"]
    check(
        record["hardware"] == expected and record["decoder"] == "none",
        "wrong cost host",
    )
    check(
        sha(forecasts) == sha(ROOT / "output/prediction/predictions.jsonl")
        and record["pin"] == check_seal(),
        "different forecast",
    )
    check(
        record["code"] == sha(ROOT / "code/choice_cost.py")
        and record["plan"] == sha(ROOT / "prep/calibration.json"),
        "cost inputs",
    )
    check(
        last
        < datetime.fromisoformat(record["first"])
        <= datetime.fromisoformat(record["last"]),
        "cost chronology",
    )
