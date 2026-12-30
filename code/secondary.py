"""Bind the supplementary analyses to the primary ledger before acquisition."""

from datetime import datetime
from argparse import ArgumentParser

from assets import ROOT, check, read, rows, sha, utc, write
from ledger import PIN, verify

FILES = (
    "protocol/calibration.md",
    "protocol/eligibility.md",
    "protocol/history.md",
    "protocol/order.md",
    "protocol/progress.md",
    "protocol/refusals.md",
    "protocol/mechanism.md",
    "protocol/formats.md",
    "protocol/size.md",
    "protocol/spans.md",
    "protocol/traces.md",
    "code/secondary.py",
    "code/beyond.py",
    "code/calibrate.py",
    "code/choice_cost.py",
    "code/completed.py",
    "code/effects.py",
    "code/eligibility.py",
    "code/formats.py",
    "code/hardware.py",
    "code/history.py",
    "code/history_cost.py",
    "code/history_inputs.py",
    "code/history_policy.py",
    "code/mechanism.py",
    "code/milestones.py",
    "code/order.py",
    "code/refusal_source.py",
    "code/refusals.py",
    "code/replay.py",
    "code/size.py",
    "code/spans.py",
    "code/traces.py",
    "code/transitions.py",
    "tests/test_eligibility.py",
    "tests/test_history.py",
    "tests/test_history_policy.py",
    "tests/test_order.py",
    "tests/test_refusal_source.py",
    "tests/test_refusals.py",
)


def calibration(pin, *, initialize):
    """Select public case IDs once. Recover an interrupted initialization safely."""
    from choice_cost import BUDGET, REPEATS, SEED, allocate
    from predict import layout

    path = ROOT / "prep/calibration.json"
    expected = dict(
        protocol=sha(ROOT / "protocol/calibration.md"),
        ledger=pin,
        seed=SEED,
        sensitivity=REPEATS,
        calibration_questions=BUDGET,
        lists=allocate(layout()),
    )
    if initialize and not path.exists():
        write(path, dict(utc=utc(), **expected))
    data = read(path)
    stamp = datetime.fromisoformat(data.pop("utc"))
    check(data == expected, "calibration list drift")
    check(datetime.fromisoformat(read(PIN)["utc"]) <= stamp, "lists predate ledger")
    return stamp, sha(path)


def forecast_path(root):
    """Only issue a fresh receipt before the first transfer attempt."""
    receipt = root / "prep/forecast.json"
    if receipt.exists():
        required = (
            "derived/train.jsonl",
            "derived/train-blocks.jsonl",
            "output/prediction/SHA256SUMS",
            "output/prediction/model.json",
            "output/prediction/predictions.jsonl",
        )
        check(
            all((root / name).is_file() for name in required),
            "sealed forecast inputs missing",
        )
    else:
        for block in rows(root / "data/plan.jsonl"):
            if block["phase"] == 1:
                path = root / "raw" / block["model"] / f"block-{block['number']:03d}"
                check(
                    not any(path.glob("try-*")),
                    "forecast receipt missing after transfer began",
                )
    return receipt


def verify_source(receipt, source, assignments, pairs):
    data = read(receipt)
    check(
        data.get("source") == sha(source)
        and type(data.get("assignments")) is int
        and data["assignments"] == assignments
        and type(data.get("pairs")) is int
        and data["pairs"] == pairs,
        "forecast source receipt mismatch",
    )


def validate(pin, *, initialize=False):
    path = ROOT / "prep/secondary.json"
    forecast = ROOT / "prep/forecast.json"
    files = {name: sha(ROOT / name) for name in FILES}
    create = initialize and not path.exists()
    if create:
        check(
            not forecast.exists() and not any((ROOT / "raw").glob("*/block-*/try-*")),
            "supplementary protocols must be fixed before the first trial",
        )
    declared, files["prep/calibration.json"] = calibration(pin, initialize=create)
    if create:
        write(path, dict(utc=utc(), frozen=pin, files=files))
    data = read(path)
    check(
        data["frozen"] == pin and data["files"] == files, "supplementary files changed"
    )
    written = datetime.fromisoformat(data["utc"])
    check(declared <= written, "lists follow supplementary protocols")
    for stamp in (ROOT / "raw").glob("*/block-*/try-*/accepted.json"):
        # Unfinished attempts can have an incomplete begin file. Check only
        # committed blocks, whose manifests are verified separately on replay.
        start = read(stamp.with_name("begin.json"))["before"]["utc"]
        check(written <= datetime.fromisoformat(start), "secondary follows a trial")
    if forecast.exists():
        check(written < datetime.fromisoformat(read(forecast)["utc"]), "late protocol")
        # Check the receipt on replay too, without refitting or rerunning seal.py.
        forecast_path(ROOT)
        source = ROOT / "derived/train.jsonl"
        predictions = ROOT / "output/prediction/predictions.jsonl"
        with source.open("rb") as x, predictions.open("rb") as y:
            verify_source(forecast, source, sum(1 for _ in x), sum(1 for _ in y))
    return sha(path)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--initialize", action="store_true", help="Create once before trials"
    )
    args = parser.parse_args()
    print("Supplementary protocols", validate(verify(), initialize=args.initialize))
