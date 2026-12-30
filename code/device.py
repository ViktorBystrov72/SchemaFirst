"""One process at a time. Never control other queues."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter_ns as now

from assets import CACHE, ROOT, check, sha, utc
from cases import digest, hint_ids, limit, prompt_ids


def environment():
    return dict(
        hardware=subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        memory=int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        packages={
            k: version(k)
            for k in (
                "mlx",
                "mlx-metal",
                "mlx-lm",
                "transformers",
                "numpy",
                "tokenizers",
                "dflash",
            )
        },
        os=platform.mac_ver()[0],
        python=platform.python_version(),
    )


def background():
    therm = subprocess.run(
        ["pmset", "-g", "therm"], capture_output=True, text=True, timeout=10
    )
    power = subprocess.check_output(["pmset", "-g", "batt"], text=True, timeout=10)
    check("AC Power" in power, "external power is required for timing")
    return dict(
        utc=utc(),
        load=os.getloadavg(),
        thermal=therm.stdout.strip()[:600],
        power=power.splitlines()[0],
    )


@contextmanager
def exclusive(path=None):
    lock = Path(path) if path else CACHE / "transfer-886" / "device.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        background()
        yield


def sources():
    files = [
        "assets.py",
        "write_once.py",
        "engine.py",
        "cases.py",
        "device.py",
        "pilot.py",
        "verify.py",
        "plan.py",
    ]
    return {"code/" + name: sha(ROOT / "code" / name) for name in files}


def ensure_device(e, meta):
    check(e.block_size == meta["block"] and sorted(e.eos) == meta["eos"], "metadata")
    check(e.max_context >= meta["maximum"], "insufficient context")
    check(e.stages[1] > e.stages[0] >= 0 and e.stages[2] > e.stages[1], "weights")


def trial(e, row, method, model, number, rep, slot):
    """Time through host text, including both builders. Hash and score outside."""
    mx = e.mx
    tok = e.tokenizer
    mx.synchronize()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    start = now()
    p = prompt_ids(tok, row)
    built = now()
    h = hint_ids(tok, row, method, e.block_size)
    ready = now()
    result = e.generate(p, method, h, limit(row), e.eos, start)
    ids = result["ids"]
    done = ids[-1] in e.eos
    text = tok.decode(
        ids[:-1] if done else ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    mx.synchronize()
    finish = now()
    peak = mx.get_peak_memory()
    return dict(
        model=model,
        number=number,
        id=row["id"],
        suite=row["suite"],
        rep=rep,
        slot=slot,
        method=method,
        block=e.block_size,
        ns=finish - start,
        prepare_ns=built - start,
        ready_ns=ready - start,
        prompt_len=len(p),
        prompt_sha=digest(p),
        prefix_len=len(h),
        hint=h,
        ids_sha=digest(ids),
        done=done,
        text=text,
        base=base,
        peak=peak,
        **result,
    )


def pilot_prompt(tok, instruction):
    text = tok.apply_chat_template(
        [dict(role="user", content=instruction)],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
        date_string="29 Dec 2026",
    )
    return list(tok.encode(text, add_special_tokens=False))


COPY = 'Print exactly this JSON and nothing else: {"name": "send", "arguments": {"value": "ocean"}}'
LONG = "Copy this sequence, without any extra text: " + " ".join(
    str(3 * i + 1) for i in range(30)
)
PREFIX = '{"name": "send", "arguments": {"value": "'


def warmup(e):
    p = pilot_prompt(e.tokenizer, COPY)
    h = e.tokenizer.encode(PREFIX, add_special_tokens=False)[: e.block_size]
    for mode in ("ar", "dflash", "schema", "wrong", "header"):
        proposal = [h[0], min(e.eos), *h[2:]] if mode == "wrong" else h
        result = e.generate(p, mode, proposal, 26, e.eos, now())
        check(bool(result["ids"]), "failed warm-up")
        e.tokenizer.decode(
            result["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
    e.mx.synchronize()
