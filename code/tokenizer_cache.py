"""Obtain just the four public tokenizer files needed to repeat the CPU checks."""

from argparse import ArgumentParser
from pathlib import Path
import os

from assets import MODELS, ROOT, check, fetch, index, paths, read, single


def populate(root: Path, download: bool) -> None:
    catalog = index()
    models = read(ROOT / "data/models.json")
    paths_by_digest = {}
    needed = []
    for m in MODELS:
        location = paths(m, root)[0] / "tokenizer.json"
        target = catalog[m]["target"]
        meta = target["files"]["tokenizer.json"]
        canonical = models[m]["files"]["target/tokenizer.json"]
        digest = canonical["sha256"]
        if location.is_file():
            check(single(location, meta) == canonical, "local tokenizer mismatch", m)
            paths_by_digest[digest] = location
        elif digest not in paths_by_digest:
            url = f"https://huggingface.co/{target['repo']}/resolve/{target['ref']}/tokenizer.json"
            paths_by_digest[digest] = location
            needed.append((location, url, meta))
    if download:
        fetch(needed, workers=3)
    for m in MODELS:
        target = paths(m, root)[0] / "tokenizer.json"
        meta = catalog[m]["target"]["files"]["tokenizer.json"]
        canonical = models[m]["files"]["target/tokenizer.json"]
        if not target.is_file():
            check(download, "missing tokenizer", m)
            source = paths_by_digest[canonical["sha256"]]
            check(single(source, meta) == canonical, "source mismatch", m)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)
        check(single(target, meta) == canonical, "target mismatch", m)
    print(
        "Checked",
        len(MODELS),
        "model tokenizers,",
        len(paths_by_digest),
        "different contents",
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument(
        "--download",
        action="store_true",
        help="Download missing pinned public files to the given cache.",
    )
    args = cli.parse_args()
    populate(args.root, args.download)
