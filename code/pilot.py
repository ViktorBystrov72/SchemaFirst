"""Independent synthetic prompts for an isolated memory and rollback check."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns as now

from assets import MODELS, CACHE, ROOT, check, manifest, paths, read, sha, utc, write
from device import (
    COPY,
    LONG,
    PREFIX,
    ensure_device,
    environment,
    exclusive,
    pilot_prompt,
    sources,
    warmup,
)
from engine import Engine
from verify import new_attempt


def generate(e, p, method, hint, cap):
    e.mx.synchronize()
    e.mx.reset_peak_memory()
    base = e.mx.get_active_memory()
    t = now()
    r = e.generate(p, method, hint, cap, e.eos, t)
    e.mx.synchronize()
    return dict(
        method=method, ns=now() - t, base=base, peak=e.mx.get_peak_memory(), **r
    )


def run(args):
    model = args.model
    folder = new_attempt(args.out / model / args.kind)
    started = utc()
    files = sources()
    info = environment()
    lst = read(ROOT / "prep/assets" / (model + ".json"))
    check(lst == manifest(model, args.root), "weights")
    target, draft = paths(model, args.root)
    meta = read(ROOT / "data/models.json")[model]
    isolate = args.kind == "target"
    write(
        folder / "begin.json",
        dict(utc=started, environment=info, runner=files, model=model, kind=args.kind),
    )
    e = Engine(target, None if isolate else draft)
    tok = e.tokenizer
    if not isolate:
        ensure_device(e, meta)
    results = []
    for prompt in (COPY, LONG):
        p = pilot_prompt(tok, prompt)
        cap = 36 if prompt == COPY else 48
        hint = list(tok.encode(PREFIX, add_special_tokens=False))[: meta["block"]]
        short = e.full_prefix(p, 5, e.eos)
        base = generate(e, p, "ar", [], cap)
        check(
            short[0] == base["ids"][0] and len(base["ids"]) > 5, "prefill or early stop"
        )
        all_outputs = [base]
        reference = None
        if not isolate:
            import dflash.model_mlx as df

            # The published generator splits the last prefill position.
            # Retain a difference if that path changes a low-margin decision.
            reference = [
                t
                for r in df.stream_generate(e.model, e.draft, tok, p, max_tokens=cap)
                for t in r.tokens
            ]
            e._release()
            e.mx.synchronize()
            wrong = [-1, min(e.eos), *hint[2:]]
            force = base["ids"][: meta["block"]]
            deny = [-1, *force[1:]]
            for m, h in (
                ("dflash", []),
                ("schema", hint),
                ("wrong", wrong),
                ("header", force[:6]),
                ("schema", force),
                ("schema", deny),
                ("dflash", []),
            ):
                item = generate(e, p, m, h, cap)
                item["hint"] = h
                all_outputs.append(item)
            _, d, s, w, h, f, fallback, again = all_outputs
            check(
                w["log"][1][0] == "wrong" and w["log"][1][3] == 0,
                "failed negative control",
            )
            check(
                h["log"][1][0] == "header" and f["log"][1][0] == "schema",
                "failed guided branch",
            )
            check(
                d["ids"] == again["ids"] == fallback["ids"]
                and fallback["log"][1][0] == "dflash",
                "nonrepeatable",
            )
            check(d["ids"][0] == w["ids"][0] == s["ids"][0] == short[0], "first ID")
            check(d["ids"][1] == w["ids"][1], "wrong proposal accepted")
            if prompt == COPY:
                check(
                    w["ids"]
                    == base["ids"]
                    == d["ids"]
                    == s["ids"]
                    == h["ids"]
                    == f["ids"],
                    "copy replay",
                )
        results.append(
            dict(prompt=p, full=short, reference=reference, runs=all_outputs)
        )
    if not isolate:
        warmup(e)
    check(sources() == files, "source drift")
    report = dict(
        model=model,
        kind=args.kind,
        stages=e.stages,
        eos=sorted(e.eos),
        block=e.block_size,
        gdn=e.gdn,
        budget=e.max_context,
        probes=results,
        utc=utc(),
        start=sha(folder / "begin.json"),
    )
    write(folder / "passed.json", report)
    print(
        "passed",
        model,
        args.kind,
        e.stages,
        [
            (
                r["full"] == r["runs"][0]["ids"][:5],
                r["reference"] == r["runs"][1]["ids"] if not isolate else None,
            )
            for r in results
        ],
        sha(folder / "passed.json"),
        flush=True,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=ROOT / "prep/pilot")
    parser.add_argument("--lock", type=Path)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("kind", choices=["target", "pair"])
    args = parser.parse_args()
    with exclusive(args.lock):
        run(args)


if __name__ == "__main__":
    main()
