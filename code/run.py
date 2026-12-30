"""Measure one model on an idle device, resuming only entire paired blocks."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

from assets import (
    MODELS,
    SOURCE,
    CACHE,
    ROOT,
    check,
    manifest,
    paths,
    read,
    sha,
    utc,
    write,
)
from cases import digest
from device import background, ensure_device, environment, exclusive, trial, warmup
from engine import Engine
from secondary import validate
from ledger import PIN, verify
from plan import build, slots
from verify import (
    check_block,
    commit,
    committed,
    folder,
    inputs,
    load_block,
    new_attempt,
    save_block,
)


def check_seal():
    sealed = read(ROOT / "prep/forecast.json")
    f = ROOT / "output/prediction/SHA256SUMS"
    check(sha(f) == sealed["sha256"] and sealed["pin"] == sha(PIN), "unsealed forecast")
    lines = f.read_text().splitlines()
    check(lines, "empty forecast")
    for line in lines:
        value, name = line.split("  ", 1)
        check(
            Path(name).name == name and sha(f.parent / name) == value,
            "changed forecast file",
        )
    return sealed["sha256"]


def measure(args):
    with exclusive(args.lock):
        model = args.model
        pin = verify()
        validate(pin)
        guard = check_seal() if args.phase else None
        check(model in SOURCE or args.phase == 1, "not a source model")
        public, features, blocks, meta = inputs(model)
        info = environment()
        check(
            info == read(PIN)["models"][model]["pilots"]["pair"]["environment"],
            "hardware or dependency drift",
        )
        todo = []
        for b in blocks:
            if b["phase"] != args.phase:
                continue
            d = folder(args.out, b)
            attempt = committed(d, b, pin)
            if attempt:
                check_block(load_block(attempt / "events.jsonl.gz"), b, features, meta)
            else:
                todo.append(b)
        print(utc(), "remaining", model, args.phase, len(todo), flush=True)
        if not todo:
            return
        catalog = manifest(model, args.root)
        check(catalog == read(ROOT / f"prep/assets/{model}.json"), "weight drift")
        e = Engine(*paths(model, args.root))
        ensure_device(e, meta)
        check(
            build(model, e.tokenizer, public) == list(features.values()),
            "tokenizer drift",
        )
        warmup(e)
        check(verify() == pin, "pin changed after load")
        if args.limit is not None:
            todo = todo[: args.limit]
        for i, b in enumerate(todo):
            attempt = new_attempt(folder(args.out, b))
            state = background()
            write(
                attempt / "begin.json",
                dict(
                    model=model,
                    number=b["number"],
                    pin=pin,
                    phase=args.phase,
                    guard=guard,
                    stages=e.stages,
                    machine=info,
                    block=digest(b),
                    before=state,
                ),
            )
            e.mx.clear_cache()
            events = []
            start = perf_counter()
            for uid, method, rep, slot in slots(b):
                event = trial(e, public[uid], method, model, b["number"], rep, slot)
                events.append(event)
            elapsed = perf_counter() - start
            end = background()
            log = attempt / "events.jsonl.gz"
            save_block(log, events)
            write(
                attempt / "end.json", dict(after=end, wall=elapsed, events=len(events))
            )
            saved = load_block(log)
            check(saved == events, "persistence")
            check_block(saved, b, features, meta)
            check(sha(PIN) == pin, "pin changed during block")
            commit(attempt, b, pin)
            check(committed(attempt.parent, b, pin) == attempt, "commit check")
            print(
                utc(),
                model,
                args.phase,
                i + 1,
                len(todo),
                b["number"],
                len(events),
                round(elapsed, 2),
                flush=True,
            )
        check(verify() == pin, "pin changed during run")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=CACHE)
    p.add_argument("--out", type=Path, default=ROOT / "raw")
    p.add_argument("--lock", type=Path)
    p.add_argument(
        "--limit", type=int, help="Optional maximum number of complete new blocks"
    )
    p.add_argument("model", choices=MODELS)
    p.add_argument("phase", choices=(0, 1), type=int)
    args = p.parse_args()
    check(args.limit is None or args.limit > 0, "block limit")
    measure(args)


if __name__ == "__main__":
    main()
