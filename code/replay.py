"""Replay the measurements on CPU. No network, MLX, or access to checkpoint weights.

Write into a new directory. The recorded forecast must agree byte for byte
before any holdout scores are computed."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys

from assets import ROOT, check, sha, write
from secondary import validate
from ledger import verify
from run import check_seal

ANALYSES = (
    "effects",
    "mechanism",
    "hardware",
    "traces",
    "size",
    "spans",
    "formats",
    "prediction",
    "milestones",
    "transitions",
    "beyond",
)


def execute(*args):
    print("Running", Path(args[0]).name, flush=True)
    subprocess.run(
        [sys.executable, "-B", *map(str, args)],
        cwd=ROOT,
        env={
            **os.environ,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_OFFLINE": "1",
            "PYTHONPATH": str(ROOT / "code"),
        },
        check=True,
    )


def sequence(commands, jobs):
    # A worker may write only its own new files. No shared cache is modified.
    with ThreadPoolExecutor(max_workers=jobs) as group:
        results = [group.submit(execute, *record) for record in commands]
        for f in results:
            f.result()


def identical(left, right):
    check(sha(left) == sha(right), "replay changed", left, right)


def replay_fit(derived, destination):
    seal = check_seal()
    execute("code/extract.py", "train", "--out", derived)
    for name in ("train.jsonl", "train-blocks.jsonl"):
        identical(derived / name, ROOT / "derived" / name)
    execute(
        "code/predict.py",
        "fit",
        "--features",
        "data/features.jsonl",
        "--rows",
        derived / "train.jsonl",
        "--out",
        destination,
    )
    for name in ("model.json", "predictions.jsonl", "SHA256SUMS"):
        identical(destination / name, ROOT / "output/prediction" / name)
    check(sha(destination / "SHA256SUMS") == seal, "forecast pin")
    return seal


def replay(folder, tokenizers, jobs):
    pin = verify()
    receipt = validate(pin)
    folder.mkdir(parents=True, exist_ok=False)
    derived = folder / "derived"
    fit = folder / "prediction"
    guard = replay_fit(derived, fit)
    raw = derived / "rows.jsonl"
    commands = [
        ("code/extract.py", "full", "--out", derived, "--decode-root", tokenizers),
        (
            "code/spans.py",
            "--decode-root",
            tokenizers,
            "--out",
            derived / "spans.json",
            "--rows",
            derived / "span-rows.jsonl",
        ),
        ("code/hardware.py", "--out", derived / "hardware.json"),
    ]
    sequence(commands, jobs)
    commands = [
        ("code/effects.py", "--rows", raw, "--out", derived / "effects.json"),
        ("code/mechanism.py", "--rows", raw, "--out", derived / "mechanism.json"),
        (
            "code/predict.py",
            "score",
            "--rows",
            raw,
            "--features",
            "data/features.jsonl",
            "--fit",
            fit,
            "--seal",
            guard,
            "--out",
            derived / "prediction.json",
        ),
        (
            "code/size.py",
            "--rows",
            raw,
            "--forecasts",
            fit / "predictions.jsonl",
            "--out",
            derived / "size.json",
        ),
        ("code/traces.py", "--rows", raw, "--out", derived),
        ("code/milestones.py", "--rows", raw, "--out", derived / "milestones.json"),
        (
            "code/transitions.py",
            "--rows",
            raw,
            "--decode-root",
            tokenizers,
            "--out",
            derived / "transitions.json",
        ),
        ("code/beyond.py", "--rows", raw, "--out", derived / "beyond.json"),
    ]
    sequence(commands, jobs)
    execute(
        "code/formats.py",
        "--rows",
        raw,
        "--effects",
        derived / "effects.json",
        "--out",
        derived / "formats.json",
    )
    for name in ANALYSES:
        check((derived / (name + ".json")).is_file(), "missing analysis", name)
    check(
        pin == verify() and guard == check_seal() and validate(pin) == receipt,
        "study changed while replaying",
    )
    summary = {
        str(p.relative_to(folder)): sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }
    from completed import replay_files

    check(set(summary) == replay_files(ANALYSES), "unexpected or incomplete replay")
    write(
        folder / "replayed.json",
        dict(pin=pin, forecast=guard, secondary=receipt, files=summary),
    )
    print(f"Verified {len(summary)} files. Ledger {pin}, forecast {guard}.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--decode-root",
        required=True,
        type=Path,
        help="Cache created by tokenizer_cache.py or assets.py",
    )
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    replay(
        args.out.resolve(),
        args.decode_root.resolve(),
        args.jobs,
    )
