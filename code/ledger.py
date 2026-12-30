"""Bind each run to the pilot, exact local artifacts and predeclared methods."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

from assets import ROOT, MODELS, check, read, sha, utc, write
from device import sources
from verify import inputs

PIN = ROOT / "prep/frozen.json"
FILES = [
    "protocol/weights.json",
    "protocol/prediction.md",
    "protocol/quality.md",
    "protocol/measurement.md",
    "data/models.json",
    "data/features.jsonl",
    "data/plan.jsonl",
    "code/ledger.py",
    "code/metadata.py",
    "code/requirements-plan.txt",
    "input/build_inputs.py",
    "code/run.py",
    "code/extract.py",
    "code/series.sh",
    "code/seal.py",
    "code/quality.py",
    "code/predict.py",
    "code/decode_audit.py",
    "code/requirements-mlx.txt",
    "code/requirements-cpu.txt",
]


def collect():
    result = sources()
    from secondary import FILES as supplementary

    for rel in (*FILES, *supplementary):
        result[rel] = sha(ROOT / rel)
    return result


def pilots(model, root, files):
    result = {}
    for role in ("target", "pair"):
        d = root / model / role
        passed = sorted(d.glob("try-*/passed.json"))
        check(passed, "pilot missing", model, role)
        f = passed[-1]
        b = f.with_name("begin.json")
        begin = read(b)
        info = read(f)
        check(
            begin["runner"] == files and info["start"] == sha(b),
            "pilot drift",
            model,
            role,
        )
        check(
            begin["kind"] == info["kind"] == role
            and begin["model"] == info["model"] == model,
            "pilot swapped",
        )
        check(
            len(info["probes"]) == 2
            and all(
                p["runs"][0]["ids"][: len(p["full"])] == p["full"]
                for p in info["probes"]
            ),
            "uncached prefix mismatch",
            model,
            role,
        )
        result[role] = dict(
            attempt=f.parent.name,
            begin=sha(b),
            passed=sha(f),
            environment=begin["environment"],
        )
    check(
        result["target"]["environment"] == result["pair"]["environment"],
        "pilot environment",
    )
    return result


def one_environment(models):
    first = models[MODELS[0]]["pilots"]["pair"]["environment"]
    for m in MODELS:
        for role in ("target", "pair"):
            check(
                models[m]["pilots"][role]["environment"] == first,
                "different pilot environments",
                m,
                role,
            )


def freeze(output):
    from metadata import verify_plan

    verify_plan(ROOT / "data")
    pilot_files = sources()
    ready = collect()
    active = {}
    for m in MODELS:
        inputs(m)
        assets = ROOT / f"prep/assets/{m}.json"
        active[m] = dict(
            assets=sha(assets), pilots=pilots(m, ROOT / "prep/pilot", pilot_files)
        )
    one_environment(active)
    write(output, dict(utc=utc(), files=ready, models=active))
    print("Frozen", sha(output), flush=True)


def verify(path=PIN):
    f = read(path)
    check(f["files"] == collect() and list(f["models"]) == list(MODELS), "file drift")
    one_environment(f["models"])
    src = sources()
    for m, item in f["models"].items():
        check(sha(ROOT / f"prep/assets/{m}.json") == item["assets"], "asset drift", m)
        check(pilots(m, ROOT / "prep/pilot", src) == item["pilots"], "pilot drift", m)
    return sha(path)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--pin", type=Path, default=PIN)
    args = p.parse_args()
    if args.freeze:
        freeze(args.pin)
    print("Verified", verify(args.pin))
