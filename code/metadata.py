"""Prepare tokenizers and configs from pinned snapshots, without any model weights."""

from __future__ import annotations

from types import SimpleNamespace

from assets import MODELS, check, fetch, index, paths, read, sha

# Fingerprints of inputs only. The scoring labels and model outputs are absent.
EXPECTED = {
    "models.json": "5893e6ec2ab811691c70a1c2e0751c7656166c15380d81fcbc6f41a6ccbfca3b",
    "features.jsonl": "cab40fc835c88abc19122e0288aeab6abcd1498c9afa865487a0ccfb1a6f1a52",
    "plan.jsonl": "269a8a26793ff8bae2df3038e5d8698031ff7a32d9cbfa7425ab8b4ef5e1a3f3",
}


def prepare(cache, download=False):
    """Only fetch declared, non-executable metadata on explicit request."""
    pending = []
    catalog = index()
    for model in MODELS:
        for directory, role in zip(
            paths(model, cache), ("target", "draft"), strict=True
        ):
            snapshot = catalog[model][role]
            files = snapshot["files"]
            if directory.exists():
                for item in directory.iterdir():
                    check(
                        item.name in files or item.name.endswith(".part"),
                        "unexpected checkpoint entry",
                        item,
                    )
            for name, entry in files.items():
                if name.endswith(".safetensors"):
                    continue
                check(name.endswith((".json", ".jinja", ".txt")), "metadata type", name)
                path = directory / name
                if not path.exists():
                    check(download, "missing metadata", path, "use --download")
                    url = f"https://huggingface.co/{snapshot['repo']}/resolve/{snapshot['ref']}/{name}"
                    pending.append((path, url, entry))
    if pending:
        fetch(pending, workers=4)
    # plan.py verifies all declared metadata hashes before parsing each snapshot.


def load_config(directory):
    """A generation config may override the target's stop IDs."""
    config = read(directory / "config.json")
    generation = directory / "generation_config.json"
    if generation.exists():
        stops = read(generation).get("eos_token_id")
        if stops:
            config["eos_token_id"] = stops
    return config


def load_tokenizer(directory, eos_token_ids=None):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False
    )
    stop = tok.eos_token_id if eos_token_ids is None else eos_token_ids
    stops = [stop] if type(stop) is int else stop
    check(stops and all(type(i) is int and i >= 0 for i in stops), "invalid EOS")
    return SimpleNamespace(
        encode=tok.encode,
        apply_chat_template=tok.apply_chat_template,
        eos_token_ids=set(stops),
    )


def verify_plan(data):
    for name, digest in EXPECTED.items():
        check(sha(data / name) == digest, "input plan differs from the reference", name)
