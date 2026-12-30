"""Build the paired order and input-only features before timing."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from itertools import permutations
import os
from pathlib import Path
from random import Random

from assets import (
    CACHE,
    ROOT,
    KNOWN,
    MODELS,
    SOURCE,
    SUITES,
    block_width,
    check,
    manifest,
    paths,
    read,
    write,
)
from cases import COUNTS, digest, hint_ids, limit, load_cases, prompt_ids

SEED = 886305
BATCH = 12


def methods(suite):
    return ("ar", "dflash", "schema", "header" if suite == "bfcl" else "wrong")


def phase(model, suite):
    return 0 if model in SOURCE and suite in KNOWN else 1


def schedule(model, cases):
    rng = Random(SEED + MODELS.index(model))
    result = []
    for suite in SUITES:
        uids = sorted(u for u, row in cases.items() if row["suite"] == suite)
        check(len(uids) == COUNTS[suite], "questions", suite)
        rng.shuffle(uids)
        choices = list(permutations(methods(suite)))
        n = len(uids)
        orders = choices * (n // 24)
        if n % 24:
            for _ in range(10000):
                extra = rng.sample(choices, n % 24)
                # Count both repetitions. Each method spends equal time in
                # outer and inner positions by construction, up to one slot.
                freq = Counter(
                    (i, m)
                    for seq in extra
                    for p in (seq, seq[::-1])
                    for i, m in enumerate(p)
                )
                if max(freq.values()) - min(freq.values()) <= 1 and len(freq) == 16:
                    orders += extra
                    break
            else:
                raise ValueError("failed to balance")
        rng.shuffle(orders)
        for start in range(0, n, BATCH):
            entries = list(
                zip(
                    uids[start : start + BATCH],
                    orders[start : start + BATCH],
                    strict=True,
                )
            )
            first = [[uid, m] for uid, order in entries for m in order]
            result.append(
                dict(model=model, suite=suite, phase=phase(model, suite), first=first)
            )
    rng.shuffle(result)
    result.sort(key=lambda b: b["phase"])
    return [dict(number=i, **b) for i, b in enumerate(result)]


def slots(block):
    first = block["first"]
    for rep, seq in enumerate((first, reversed(first))):
        for i, (uid, m) in enumerate(seq):
            yield uid, m, rep, i % 4


def build(model, tok, cases):
    width = block_width(model)
    records = []
    for uid, row in cases.items():
        suite = row["suite"]
        p = prompt_ids(tok, row)
        control = methods(suite)[-1]
        h = hint_ids(tok, row, control, width)
        s = hint_ids(tok, row, "schema", width)
        check(p and 2 <= len(h) <= width and 2 <= len(s) <= width, model, uid, h, s)
        check(
            h == s[: len(h)]
            if control == "header"
            else h == [s[0], min(tok.eos_token_ids), *s[2:]],
            "hint alignment",
            uid,
        )
        records.append(
            dict(
                id=uid,
                model=model,
                suite=suite,
                block=width,
                prompt_len=len(p),
                prompt_sha=digest(p),
                prefix_len=len(s),
                schema=s,
                control=h,
                limit=limit(row),
            )
        )
    return records


def main():
    p = ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root", type=Path, default=CACHE)
    p.add_argument("--out", type=Path, default=ROOT / "data")
    p.add_argument(
        "--cpu",
        action="store_true",
        help="Use the offline Transformers tokenizer without MLX",
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="Download only missing pinned metadata and tokenizers",
    )
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    from metadata import prepare, verify_plan

    prepare(args.root, args.download)
    if args.cpu:
        from metadata import load_tokenizer, load_config
    else:
        from mlx_lm.utils import load_tokenizer, load_config

    cases = load_cases()
    features = []
    plan = []
    meta = {}
    for model in MODELS:
        target, draft = paths(model, args.root)
        small = manifest(model, args.root, small=True)
        tc = load_config(target)
        dc = read(draft / "config.json")
        bc = dc.get("dflash_config", {})
        width = bc.get("block_size", dc.get("block_size"))
        check(width == block_width(model), model, "width", width)
        tok = load_tokenizer(target, eos_token_ids=tc.get("eos_token_id"))
        group = build(model, tok, cases)
        plan.extend(schedule(model, cases))
        features.extend(group)
        txt = tc.get("text_config", tc)
        meta[model] = dict(
            eos=sorted(tok.eos_token_ids),
            vocab=txt["vocab_size"],
            window=txt.get("sliding_window"),
            block=width,
            target=tc["model_type"],
            files=small,
            maximum=max(r["prompt_len"] + r["limit"] for r in group),
        )
        print(
            model,
            meta[model]["eos"],
            meta[model]["maximum"],
            meta[model]["window"],
            {
                s: sorted({x["prefix_len"] for x in group if x["suite"] == s})
                for s in SUITES
            },
            flush=True,
        )
    write(args.out / "features.jsonl", features, lines=True)
    write(args.out / "plan.jsonl", plan, lines=True)
    write(args.out / "models.json", meta)
    verify_plan(args.out)


if __name__ == "__main__":
    main()
