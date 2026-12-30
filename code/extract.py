"""Reconstruct source-only training inputs or the full post-seal analysis table."""

from __future__ import annotations

from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from assets import ROOT, MODELS, SOURCE, check, read, write, sha
from cases import digest
from ledger import PIN, verify
from run import check_seal
from verify import inputs, folder, committed, load_block, check_block

SOURCE_KEYS = (
    "model",
    "id",
    "suite",
    "rep",
    "method",
    "ns",
    "block",
    "prompt_len",
    "prefix_len",
)


def train(row):
    return {key: row[key] for key in SOURCE_KEYS}


def summary(row, f):
    log = row["log"]
    first = log[1] if len(log) > 1 else ["stop", [], [], 0, 0, 0, log[0][-1]]
    return dict(
        **train(row),
        **{
            k: row[k]
            for k in (
                "number",
                "slot",
                "ids_sha",
                "base",
                "peak",
                "prepare_ns",
                "ready_ns",
            )
        },
        text_sha=digest(row["text"]),
        length=len(row["ids"]),
        rounds=len(log),
        prefill_ns=log[0][-1],
        first_ns=first[-1],
        last_ns=log[-1][-1],
        first=first[0],
        accepted=first[3],
        offered=len(first[1]),
        first_emitted=first[4],
        target_nodes=sum(t[5] for t in log),
        drafts=sum(t[0] == "dflash" for t in log),
        total_accepted=sum(t[3] for t in log),
        agree=f["schema"][0] == row["ids"][0],
        same_hint=f["schema"] == f["control"],
    )


def audit(root, training=False, decode_root=None):
    pin = verify()
    info = read(PIN)
    cut = None
    guard = None
    if not training:
        from quality import load_answers, score

        answers = load_answers()
        guard = check_seal()
        cut = datetime.fromisoformat(read(ROOT / "prep/forecast.json")["utc"])
    data = []
    blocks = []
    decode = {}
    for m in SOURCE if training else MODELS:
        public, features, plan, meta = inputs(m)
        machine = info["models"][m]["pilots"]["pair"]["environment"]
        archives = []
        for b in plan:
            if training and b["phase"] != 0:
                continue
            loc = folder(root, b)
            a = committed(loc, b, pin)
            check(a, "missing", loc)
            start, end = read(a / "begin.json"), read(a / "end.json")
            check(
                start["machine"] == machine
                and start["model"] == m
                and start["pin"] == pin
                and start["phase"] == b["phase"]
                and start["number"] == b["number"]
                and start["block"] == digest(b)
                and start["guard"] == (guard if b["phase"] else None),
                "start",
                loc,
            )
            t0 = datetime.fromisoformat(start["before"]["utc"])
            t1 = datetime.fromisoformat(end["after"]["utc"])
            check(datetime.fromisoformat(info["utc"]) <= t0 <= t1, "clock", loc)
            if not training:
                check((t1 < cut if b["phase"] == 0 else cut < t0), "phase clock", loc)
            archive = a / "events.jsonl.gz"
            archives.append(archive)
            events = load_block(archive)
            check_block(events, b, features, meta)
            check(
                end["events"] == len(events)
                and sum(x["ns"] for x in events) <= end["wall"] * 1e9,
                "event count/time",
                loc,
            )
            blocks.append(
                dict(
                    model=m,
                    number=b["number"],
                    phase=b["phase"],
                    suite=b["suite"],
                    attempt=a.name,
                    events=len(events),
                    duration_s=end["wall"],
                    start=t0.isoformat(),
                    end=t1.isoformat(),
                    sha256=sha(a / "accepted.json"),
                )
            )
            for r in events:
                if training:
                    if r["method"] in ("schema", "dflash"):
                        data.append(train(r))
                else:
                    uid = r["id"]
                    item = summary(r, features[uid])
                    item.update(score(public[uid], answers[uid], r["text"], r["done"]))
                    data.append(item)
        if decode_root is not None:
            from assets import paths
            from decode_audit import audit as decode_audit

            decode[m] = decode_audit(
                m, paths(m, decode_root)[0] / "tokenizer.json", archives
            )
    check(
        len(blocks) == (201 if training else 664)
        and len(data) == (9624 if training else 63616),
        "count",
    )
    previous = None
    for b in sorted(blocks, key=lambda b: b["start"]):
        check(previous is None or b["start"] > previous, "overlap")
        previous = b["end"]
    return data, blocks, decode


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "full"))
    p.add_argument("--raw", type=Path, default=ROOT / "raw")
    p.add_argument("--out", type=Path, default=ROOT / "derived")
    p.add_argument("--decode-root", type=Path, help="Also decode all saved IDs locally")
    args = p.parse_args()
    data, blocks, decode = audit(args.raw, args.stage == "train", args.decode_root)
    dest = args.out / ("train.jsonl" if args.stage == "train" else "rows.jsonl")
    write(dest, data, lines=True)
    write(args.out / (args.stage + "-blocks.jsonl"), blocks, lines=True)
    if decode:
        write(args.out / (args.stage + "-tokens.json"), decode)
    print(args.stage, len(blocks), len(data), sha(dest))


if __name__ == "__main__":
    main()
