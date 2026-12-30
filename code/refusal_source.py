"""Bind the refusal analysis to a complete replay of this package's own run."""

from assets import ROOT, check, read, sha
import completed

TABLES = {
    "source": "derived/rows.jsonl",
    "blocks_sha256": "derived/full-blocks.jsonl",
    "traces_sha256": "derived/traces.json",
    "hardware_sha256": "derived/hardware.json",
}


def provenance(source, raw, traces, hardware, hashes):
    """Check the ledger, the sealed prediction, the replay and all accepted blocks."""
    check(raw.resolve() == (ROOT / "raw").resolve(), "use this run's accepted blocks")
    machine = hardware["environment"]
    synthetic = machine.get("synthetic", False)
    label = machine.get("hardware")
    check(
        type(synthetic) is bool
        and (
            synthetic
            or (
                isinstance(label, str)
                and label.strip()
                and "synthetic" not in label.casefold()
            )
        )
        and all(
            d.get("synthetic", synthetic) is synthetic
            for d in (traces, traces["meta"], hardware)
        ),
        "missing or inconsistent synthetic marker",
    )
    host, _ = completed.evidence(source / "rows.jsonl", preview=synthetic)
    replay = read(source.parent / "replayed.json")
    meta = traces["meta"]
    check(
        host == machine
        and hardware["pin"] == meta["pin"] == replay["pin"]
        and meta["guard"] == replay["forecast"]
        and meta["secondary"] == replay["secondary"]
        and meta["source"] == hashes["source"]
        and all(hashes[k] == replay["files"][name] for k, name in TABLES.items())
        and hashes["protocol"] == sha(ROOT / "protocol/refusals.md"),
        "refusal inputs do not match this replay",
    )
    check(
        meta["blocks"] == 664
        and traces["counts"]["pairs"] == 15904
        and traces["counts"]["repeat_comparisons"] == 31808,
        "incomplete trace counts",
    )
    return synthetic
