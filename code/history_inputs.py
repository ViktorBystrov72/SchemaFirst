"""Bind the optional DFlash history analysis to one completed local study."""

import csv

from assets import MODELS, ROOT, SUITES, check, read, sha
from calibrate import load_checked
from choice_cost import PLAN
from effects import DRAWS, SEEDS


def bindings(source, predictions, cost, calibration):
    """Use file digests so analysis can move to another CPU without retiming."""
    return dict(
        ledger=sha(ROOT / "prep/frozen.json"),
        secondary=sha(ROOT / "prep/secondary.json"),
        plan=sha(PLAN),
        source=sha(source),
        forecast=sha(predictions),
        cost=sha(cost),
        calibration=sha(calibration),
    )


def baseline(source, predictions, cost, calibration, preview):
    links = bindings(source, predictions, cost, calibration)
    earlier, lookup = load_checked(source, predictions, cost, preview)
    prior = read(calibration)
    check(
        prior["preview"] is preview
        and all(
            prior[key] == links[key] for key in ("source", "forecast", "cost", "plan")
        )
        and prior["cost_ns"] == lookup
        and prior["positive"] == earlier["positive"]
        and prior["draws"] == DRAWS
        and prior["seeds"] == SEEDS
        and set(prior["models"]) == set(MODELS)
        and all(set(cells) == set(SUITES) for cells in prior["models"].values())
        and links == bindings(source, predictions, cost, calibration),
        "unverified 32-run baseline",
    )
    return earlier, lookup, prior, links


def export_checks(result, dest, arms, methods):
    """Copy the exact four pooled contrasts from the JSON report."""
    records = []
    for arm in arms:
        for method in methods:
            contrast = result["checks"][arm]["effects"]["measured"][method]["ms"]
            records.append(
                dict(
                    arm=arm,
                    base=method,
                    saved_ms=contrast["estimate"],
                    lower95_ms=contrast["lower95"],
                    passes=contrast["lower95"] > 0,
                    history_supported=result["history_supported"],
                    preview=result["preview"],
                )
            )
    check(
        len(records) == 4
        and len({(r["arm"], r["base"]) for r in records}) == 4
        and result["history_supported"] == all(r["passes"] for r in records),
        "inconsistent history decision",
    )
    with (dest / "history-checks.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
