"""Summarize the isolated load tests and tokenizer-dependent proposal lengths.

This step requires neither raw trial logs nor holdout scores. Memory is reported
in bytes as tracked by MLX, not process RSS or available physical memory.
"""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from assets import MODELS, SUITES, ROOT, check, read, sha, write
from ledger import PIN, verify
from verify import inputs


def probes(first, joined):
    a = first["stages"]
    b = joined["stages"]
    check(
        len(a) == 2 and len(b) == 3 and 0 <= a[0] < a[1] and 0 <= b[0] < b[1] < b[2],
        "active memory",
    )
    outputs = []
    for isolated, pair in zip(first["probes"], joined["probes"], strict=True):
        [ar] = isolated["runs"]
        joint, d, s, r, h, forced, fallback, d2 = pair["runs"]
        check(isolated["prompt"] == pair["prompt"], "pilot prompts differ")
        check(len(isolated["full"]) == len(pair["full"]) == 5, "short comparison")
        check(
            ar["method"] == joint["method"] == "ar" and d["method"] == "dflash",
            "methods",
        )
        check(
            r["log"][1][0] == "wrong"
            and r["log"][1][3] == 0
            and r["ids"][1] == d["ids"][1],
            "failed rejection",
        )
        check(
            fallback["log"][1][0] == "dflash"
            and d["ids"] == d2["ids"] == fallback["ids"],
            "fallback",
        )
        outputs.append(
            dict(
                no_cache_target=isolated["full"] == ar["ids"][:5],
                no_cache_pair=pair["full"] == joint["ids"][:5],
                reference_same=d["ids"] == pair["reference"],
                same_ar=ar["ids"] == joint["ids"],
                dflash_ar=d["ids"] == ar["ids"],
                s_ar=s["ids"] == ar["ids"],
                reject_ar=r["ids"] == ar["ids"],
                forced_ar=forced["ids"] == ar["ids"],
                header_ar=h["ids"] == ar["ids"],
                rejected=True,
                isolated_ar_peak=ar["peak"],
                joint_ar_peak=joint["peak"],
                dflash_peak=d["peak"],
                schema_peak=s["peak"],
            )
        )
    check(len(outputs) == 2, "probe count")
    return dict(
        target_bytes=a[1] - a[0],
        target_joint_bytes=b[1] - b[0],
        draft_bytes=b[2] - b[1],
        pair_bytes=b[2] - b[0],
        draft_over_target_pct=100 * (b[2] - b[1]) / (b[1] - b[0]),
        isolated_ar_peak=max(r["isolated_ar_peak"] for r in outputs),
        pair_d_peak=max(r["dflash_peak"] for r in outputs),
        pair_s_peak=max(r["schema_peak"] for r in outputs),
        probes=outputs,
    )


def capacities(items):
    p = [r["prompt_len"] for r in items]
    k = Counter(len(r["schema"]) - 1 for r in items)
    same = sum(r["control"] == r["schema"] for r in items)
    return dict(
        n=len(p),
        min_prompt=min(p),
        max_prompt=max(p),
        min_k=min(k),
        max_k=max(k),
        mean_k=sum(i * n for i, n in k.items()) / len(p),
        counts={str(n): k[n] for n in sorted(k)},
        same_control=same,
        at_width=sum(len(r["schema"]) == r["block"] for r in items),
    )


def study():
    sealed = verify()
    pin = read(PIN)
    env = pin["models"][MODELS[0]]["pilots"]["pair"]["environment"]
    report = dict(pin=sealed, environment=env, models={})
    for m, entry in pin["models"].items():
        _, features, _, meta = inputs(m)
        pilots = {}
        stages = {}
        for kind, trial in entry["pilots"].items():
            f = ROOT / "prep" / "pilot" / m / kind / trial["attempt"] / "passed.json"
            check(
                sha(f) == trial["passed"] and trial["environment"] == env, "pilot stamp"
            )
            pilots[kind] = read(f)
            check(pilots[kind]["eos"] == meta["eos"], "pilot stop ID")
            stages[kind] = pilots[kind]["stages"]
        cells = {
            s: capacities([r for r in features.values() if r["suite"] == s])
            for s in SUITES
        }
        storage = read(ROOT / "prep/assets" / (m + ".json"))
        report["models"][m] = dict(
            width=meta["block"],
            maximum=meta["maximum"],
            window=meta["window"],
            eos=meta["eos"],
            gdn=pilots["pair"]["gdn"],
            file_bytes=sum(x["bytes"] for x in storage.values()),
            files=len(storage),
            stages=stages,
            inputs=cells,
            **probes(pilots["target"], pilots["pair"]),
        )
    report["total_files"] = sum(r["files"] for r in report["models"].values())
    report["new_file_bytes"] = sum(
        r["file_bytes"] for m, r in report["models"].items() if not m.startswith("q3_")
    )
    return report


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "derived/hardware.json")
    args = cli.parse_args()
    report = study()
    write(args.out, report)
    print(
        report["total_files"],
        "files",
        report["new_file_bytes"],
        "bytes in six new pairs",
        sha(args.out),
    )
