"""CPU checks. Reconstruct every emitted token, including the stopping token."""

from __future__ import annotations

from collections import Counter
import gzip
import json
import os
from pathlib import Path

from assets import ROOT, MODELS, SUITES, check, compact, read, rows, sha, write
from cases import COUNTS, digest, limit, load_cases
from plan import methods, schedule, slots


def verify_schedule(model, public, blocks):
    check(schedule(model, public) == blocks, model, "schedule changed")
    n = Counter()
    positions = Counter()
    for block in blocks:
        for uid, method, rep, slot in slots(block):
            suite = block["suite"]
            check(
                public[uid]["suite"] == suite and method in methods(suite),
                "method or suite",
            )
            n[uid, method, rep] += 1
            positions[suite, method, slot] += 1
    check(
        len(n) == sum(COUNTS.values()) * 8 and set(n.values()) == {1},
        model,
        "incomplete schedule",
    )
    for suite in SUITES:
        for m in methods(suite):
            check(
                [positions[suite, m, i] for i in range(4)] == [COUNTS[suite] // 2] * 4,
                "unbalanced positions",
            )


def inputs(model):
    public = load_cases()
    features = [x for x in rows(ROOT / "data/features.jsonl") if x["model"] == model]
    check(
        len(features) == len(public) and [x["id"] for x in features] == list(public),
        "features",
    )
    blocks = [x for x in rows(ROOT / "data/plan.jsonl") if x["model"] == model]
    verify_schedule(model, public, blocks)
    meta = read(ROOT / "data/models.json")[model]
    for row, f in zip(public.values(), features, strict=True):
        check(
            row["suite"] == f["suite"]
            and f["limit"] == limit(row)
            and f["block"] == meta["block"],
            "metadata",
        )
        s = f["schema"]
        h = f["control"]
        check(
            2 <= len(s) <= meta["block"]
            and 2 <= len(h) <= meta["block"]
            and f["prefix_len"] == len(s),
            "width",
        )
        check(
            (
                h == s[: len(h)]
                if f["suite"] == "bfcl"
                else h == [s[0], min(meta["eos"]), *s[2:]]
            ),
            "control",
        )
        check(
            f["prompt_len"] > 0 and f["prompt_len"] + f["limit"] <= meta["maximum"],
            "prompt length",
        )
    return public, {x["id"]: x for x in features}, blocks, meta


def trace(row, f, meta):
    mode = row["method"]
    ids = []
    max_id, stop, width = meta["vocab"], set(meta["eos"]), meta["block"]
    cap = f["limit"]
    prev = row["prepare_ns"]
    check(
        0 < prev <= row["ready_ns"] < row["ns"] and row["peak"] >= row["base"] > 0,
        "clock or memory",
    )
    check(
        row["prompt_sha"] == f["prompt_sha"]
        and row["prompt_len"] == f["prompt_len"]
        and row["block"] == width,
        "prompt drift",
    )
    hint = (
        f["schema"]
        if mode == "schema"
        else f["control"]
        if mode in ("wrong", "header")
        else []
    )
    check(row["prefix_len"] == len(hint) and row["hint"] == hint, "hint drift")
    prev = row["ready_ns"]
    for i, (source, offer, leaders, matched, emitted, nodes, elapsed) in enumerate(
        row["log"]
    ):
        left = cap - len(ids)
        check(
            left > 0
            and (not ids or ids[-1] not in stop)
            and prev < elapsed <= row["ns"],
            "step boundary",
        )
        check(
            len(leaders) == len(offer) + 1
            and all(type(v) is int and 0 <= v < max_id for v in leaders + offer),
            "leaders",
        )
        if i == 0:
            check(source == "prefill" and not offer and nodes == 0, "prefill")
        elif mode == "ar":
            check(source == "ar" and nodes == 1 and not offer, "AR")
        else:
            check(nodes == min(width, left + 1), "physical width")
            apply = i == 1 and len(hint) > 1 and (mode == "wrong" or ids[0] == hint[0])
            if apply:
                check(
                    source == mode and offer == hint[1 : 1 + left], "wrong intervention"
                )
            else:
                check(source == "dflash" and len(offer) == nodes - 1, "not DFlash")
        start = len(ids)
        n = 0
        for j, t in enumerate(leaders):
            ids.append(t)
            correct = j < len(offer) and t == offer[j]
            n += int(correct)
            if t in stop or len(ids) == cap or not correct:
                break
        check(n == matched and len(ids) - start == emitted, "acceptance mismatch")
        prev = elapsed
    check(
        ids and ids == row["ids"] and (len(ids) == cap or ids[-1] in stop),
        "unverified IDs",
    )
    check(
        row["done"] == (ids[-1] in stop) and row["ids_sha"] == digest(ids),
        "stop or hash",
    )
    check(isinstance(row["text"], str), "decoded text")


def check_block(events, block, features, meta):
    for event, (uid, method, rep, slot) in zip(events, slots(block), strict=True):
        check(
            [
                event[k]
                for k in ("model", "suite", "number", "id", "method", "rep", "slot")
            ]
            == [
                block["model"],
                block["suite"],
                block["number"],
                uid,
                method,
                rep,
                slot,
            ],
            "assignment order",
        )
        trace(event, features[uid], meta)


def save_block(path, events):
    data = ("".join(compact(event) + "\n" for event in events)).encode()
    with Path(path).open("xb") as handle:
        handle.write(gzip.compress(data, compresslevel=3, mtime=0))
        handle.flush()
        os.fsync(handle.fileno())


def load_block(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def committed(folder, block, pin):
    matches = sorted(folder.glob("try-*/accepted.json"))
    check(len(matches) <= 1, folder, "more than one accepted attempt")
    if not matches:
        return None
    attempt = matches[0].parent
    stamp = read(matches[0])
    check(
        stamp["pin"] == pin
        and stamp["block"] == digest(block)
        and stamp["files"].keys() == {"events.jsonl.gz", "begin.json", "end.json"},
        folder,
        "stamp",
    )
    for filename, value in stamp["files"].items():
        check(sha(attempt / filename) == value, folder, "changed file", filename)
    return attempt


def commit(attempt, block, pin):
    record = dict(
        pin=pin,
        block=digest(block),
        files={
            file: sha(attempt / file)
            for file in ("events.jsonl.gz", "begin.json", "end.json")
        },
    )
    tmp = attempt / "pending.json"
    write(tmp, record)
    os.link(tmp, attempt / "accepted.json")
    tmp.unlink()


def folder(root, block):
    return root / block["model"] / f"block-{block['number']:03d}"


def new_attempt(path):
    for i in range(1, 1000):
        target = path / f"try-{i:03d}"
        try:
            target.mkdir(parents=True, exist_ok=False)
            return target
        except FileExistsError:
            continue
    raise ValueError("attempt overflow")


if __name__ == "__main__":
    for model in MODELS:
        print(model, len(inputs(model)[2]))
