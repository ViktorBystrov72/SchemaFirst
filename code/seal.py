"""Create and cross-check a pre-transfer forecast using the source records only."""

from assets import ROOT, sha, utc, check, write, compact
from extract import audit
from secondary import validate
from ledger import verify
from run import check_seal
from secondary import forecast_path, verify_source
from write_once import publish_fit
from predict import layout, features, jsonl, times, manifest, verify_fit, write_fit


def create():
    pin = verify()
    validate(pin)
    receipt = forecast_path(ROOT)
    path = ROOT / "data/features.jsonl"
    x = features(jsonl(path), layout())
    data, blocks, _ = audit(ROOT / "raw", training=True)
    for filename, records in (("train.jsonl", data), ("train-blocks.jsonl", blocks)):
        dest = ROOT / "derived" / filename
        if dest.exists():
            check(
                dest.read_bytes()
                == ("".join(compact(r) + "\n" for r in records)).encode(),
                "source data drift",
            )
        else:
            write(dest, records, lines=True)
    source = ROOT / "derived/train.jsonl"
    bundle = manifest(x, times(jsonl(source), x, True), sha(path))
    folder = ROOT / "output/prediction"
    if not folder.exists():
        publish_fit(folder, bundle, write_fit, verify_fit)
    value = verify_fit(folder, bundle)
    if not receipt.exists():
        write(
            receipt,
            dict(
                utc=utc(),
                pin=pin,
                sha256=value,
                source=sha(source),
                assignments=len(data),
                pairs=len(x),
            ),
        )
    verify_source(receipt, source, len(data), len(x))
    check(check_seal() == value, "receipt mismatch")
    print("Forecast", value, flush=True)


if __name__ == "__main__":
    create()
