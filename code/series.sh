#!/bin/bash
# Keep the acquisition process on a single idle Apple Silicon host.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${PYTHON:?Use the pinned MLX interpreter}"
: "${CPU:?Use the pinned analysis interpreter}"
: "${MODEL_ROOT:?Path to the offline checkpoint cache}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
"$CPU" -B code/ledger.py
"$CPU" -B code/secondary.py --initialize
for model in q35_4 q35_9 q35_27; do
    "$PYTHON" -Bu code/run.py --root "$MODEL_ROOT" "$model" 0
done
"$CPU" -B code/secondary.py
"$CPU" -Bu code/seal.py
for model in q35_27 g4_12 llama_8 q35_4 g4_31 q35_9 q3_8 q3_4; do
    "$PYTHON" -Bu code/run.py --root "$MODEL_ROOT" "$model" 1
done
printf 'Completed all blocks at %s\n' "$(date -u '+%FT%TZ')"
