# Reproducing the SchemaFirst study

Run the examples and tests from the repository root. Section 1 needs only CPython 3.12. Section 2 rebuilds the task inputs and the experiment plan from pinned public sources. It runs the full CPU test suite. Sections 3 and 4 require an Apple silicon Mac for generation.

The repository includes [aggregate results](docs/) and the [two papers](docs/pdf/). A new run creates its own measurements. Individual requests, reference answers, model weights, generated responses and per-request logs stay local. No command executes generated calls or SQL.

## 1. Try a proposal without installing a model

Run from the package root on a POSIX system with CPython 3.12. The first three examples need only the standard library.

```sh
python3.12 -I -B example.py
python3.12 -I -B example.py --csv
printf '%s\n' 'Find a route from Oslo to Riga.' | python3.12 -I -B example.py --request -
```

The default example previews a single `route` tool and shows the proposal before tokenization. For your own tool, save this as `tool.json`.

```json
{
  "name": "weather",
  "parameters": {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"]
  }
}
```

```sh
python3.12 -I -B example.py --schema tool.json --request 'Weather in Lima?'
```

The proposed text starts with `{"name": "weather", "arguments": {"city": "`. The target still chooses every value. The program prints input information and, in run mode, token IDs to standard output. Use non-sensitive examples. The tool is already selected. The benchmark does not test choosing from a catalog or deciding whether to call a tool.

### Preview a selected MCP tool

A client may first route a request to one tool from an [MCP tools/list response](https://modelcontextprotocol.io/specification/2026-07-28/server/tools). For an offline example, save one item as `selected.json`.

```json
{
  "name": "weather",
  "inputSchema": {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"]
  }
}
```

```sh
python3.12 -I -B -S example.py --mcp-tool selected.json --request 'Weather in Lima?'
```

This produces the same proposal as `tool.json` above. The example copies just the name, optional description and input schema into the model prompt, using `parameters` for the schema. Supply a single object with named properties and at most one explicit type per property. If properties are absent, the proposal has empty arguments. Use non-sensitive schemas. The entire input schema enters the prompt.

The model proposes the name and arguments that a client could use in `tools/call` parameters. The example does not connect to a server, construct an RPC request, verify authorization or validate full JSON Schema. A client must check the selected name, arguments, permissions and user intent before execution. Catalog routing, transport and tool execution are outside the timing measurements.

### Choose from eight past DFlash responses

The [history rule](code/history_policy.py) needs no SchemaFirst runs. Use eight other request groups with the same model, drafter and format. Save the exact proposal IDs clipped to the verification width, the emitted DFlash IDs and the number of candidates accepted in the first DFlash verification. Both ID sequences include the anchor. The acceptance count excludes the anchor and bonus token. The example repeats one artificial record for clarity.

```sh
PYTHONPATH="$PWD/code" python3.12 -B -S - <<'PY'
from history_policy import Observation, choose_from_history

history = tuple(
    Observation(proposal=(10, 20, 30), output=(10, 20, 30, 40), accepted=1)
    for _ in range(8)
)
print("SchemaFirst" if choose_from_history(history) else "DFlash")
PY
```

`True` selects SchemaFirst. The rule compares matching proposal prefixes with DFlash acceptance. Pass `length_only=True` to use proposal lengths as a control. This example establishes no speed advantage. The [optional history analysis](protocol/history.md) leaves the replay and paired calibration unchanged.

## 2. Build and test on CPU

Start from a clean checkout. Check `SHA256SUMS` before modifying source files. On Linux, `sha256sum -c SHA256SUMS` can replace the first line.

```sh
shasum -a 256 -c SHA256SUMS
python3.12 -I -B -S test_example.py
python3.12 -I -B -S test_results.py
python3.12 -I -B -S -m unittest discover -s input -p 'test_*.py'
```

The commands above run offline and form the GitHub Actions test job. The full suite in `tests/` also requires the rebuilt inputs, model metadata and experiment plan. Run the following block in order.

Read [input provenance and licensing](input/README.md) and [checkpoint sources and terms](models.md) first. The commands below use `curl` over HTTPS for model files, Python for the four BFCL files and separate virtual environments for CPU and MLX. Only the explicit `--download` flags fetch missing source files or model assets. Omit the flags to use populated caches. Package installation separately needs access to dependencies.

```sh
set -e
umask 077
python3.12 -m venv .venv-cpu
export CPU="$PWD/.venv-cpu/bin/python"
export MODEL_ROOT="$HOME/.cache/tool-argument-research"
"$CPU" -m pip install -r code/requirements-plan.txt
"$CPU" -I -B input/build_inputs.py --download --out data
"$CPU" -I -B input/build_inputs.py --verify data
"$CPU" -B code/plan.py --cpu --download --root "$MODEL_ROOT"
"$CPU" -B code/tokenizer_cache.py --root "$MODEL_ROOT"
PYTHONPATH="$PWD/code" "$CPU" -B -m unittest discover -s tests -p 'test_*.py'
```

The CPU plan loads tokenizers and configurations without weight files or MLX. It verifies the digests of `data/models.json`, `data/features.jsonl` and `data/plan.jsonl`. Expect 994 requests, 994 reference records, 7,952 model–task features and 664 scheduled blocks. Use a fresh output directory when rebuilding the inputs or plan. Keep reference records out of model prompts.

The acquisition Mac used CPython 3.12.13, NumPy 2.3.5 and tokenizers 0.23.3 for CPU analysis and to fit and seal the forecast. A second Mac reproduced the forecast byte for byte with CPython 3.12.16 and the same NumPy and tokenizers versions. The acquisition Mac ran MLX in a separate environment with CPython 3.12.13 and NumPy 2.5.5.

For a new run, use the same CPU environment for the initial fit and replay. A change in numerical libraries can alter the fitted coefficients and prevent bytewise reproduction.

## 3. Compare one example on Apple silicon

Use an Apple silicon Mac connected to external power. Leave enough unified memory for a model pair and its runtime buffers. The first pair requires about 4.3 GB of weight files. The full inventory needs about 79.49 GB plus metadata, environments and logs. Runtime memory is measured separately.

```sh
python3.12 -m venv .venv-mlx
export PYTHON="$PWD/.venv-mlx/bin/python"
"$PYTHON" -m pip install -r code/requirements-mlx.txt
"$PYTHON" -B code/assets.py --download --models q35_4 --root "$MODEL_ROOT" --out prep/assets
"$PYTHON" -I -B example.py --run --model q35_4 --root "$MODEL_ROOT"
```

`--run` verifies local snapshots and runs one warmed trial each of DFlash and SchemaFirst in fixed order. It also works with `--csv`, or use `--schema` or `--mcp-tool` with `--request`. Inspect `first_source`, `first_accepted_ids`, `target_passes_including_prefill` and `reached_eos`. The flag `same_output_ids` includes the stop ID. It cannot establish action quality. Single-trial timings are for illustration only.

## 4. Run the full paired study

Keep the three exported variables from the previous sections. Use an otherwise idle host and one measurement process. The lock prevents simultaneous runs of this code on the default lock path. It cannot exclude unrelated workloads. Read [measurement and recovery](protocol/measurement.md) before starting.

```sh
set -e
umask 077
"$PYTHON" -B code/assets.py --download --root "$MODEL_ROOT" --out prep/assets
for model in q35_4 q35_9 q35_27 g4_12 g4_31 llama_8 q3_4 q3_8; do
    "$PYTHON" -B code/pilot.py --root "$MODEL_ROOT" "$model" target
    "$PYTHON" -B code/pilot.py --root "$MODEL_ROOT" "$model" pair
done
"$CPU" -B code/ledger.py --freeze
bash code/series.sh
```

Each model gets 658 single-function BFCL cases, 48 graphs in each of CSV, DOT, JSON, XML and text, and 48 SQL tasks in each of two projection conditions. Four methods and two repeats yield 63,616 assignments. Compare the schema proposal with a shorter header on BFCL and with an intentionally wrong first candidate on graphs and SQL.

The pilots check target-only and joint loading, greedy prefixes, rejection and fallback. The ledger requires the same device and MLX environment across all 16 pilots. The runner checks the MLX tokenizer against the CPU plan. [series.sh](code/series.sh) fixes the supplementary protocols and all [calibration lists](protocol/calibration.md) before the first block. Keep `prep/frozen.json`, `prep/calibration.json` and `prep/secondary.json` with this run. The series runs 201 source blocks, seals the [forecasts](protocol/prediction.md) and runs the remaining 463 blocks.

If the series process stops, restore the same environment and rerun `bash code/series.sh` once the previous process has exited. Leave prior attempts in place. An interrupted block restarts in a new directory. The runner skips completed blocks after verifying them. It prepares the training tables and forecast under temporary names before installing them. Stale `.pending-*` directories do not mark a completed step. The runner rejects changed sealed inputs. Do not refreeze the run or repeat accepted blocks. Code or environment changes require a separate run. Every run produces its own ledgers, measurements and forecast.

## 5. Replay the analysis on CPU

Use the same source tree with its generated `data/`, `prep/`, `raw/`, `derived/train*.jsonl` and `output/prediction/`. The replay requires the target tokenizer files. It does not load weights. When moving a completed run to another host, install [the CPU dependencies](code/requirements-cpu.txt) and use `code/tokenizer_cache.py --download --root "$MODEL_ROOT"` with the CPU interpreter to populate an empty tokenizer cache.

```sh
"$CPU" -B code/replay.py --decode-root "$MODEL_ROOT" --out replay-1 --jobs 2
```

Choose a new output directory for each replay. The script reconstructs the forecast byte for byte before evaluating any holdout. `replay-1/replayed.json` records hashes. `replay-1/derived/` contains the following summaries.

| File | Question |
|---|---|
| `prediction.json` | Does the predictor beat all five baselines on every [holdout](protocol/prediction.md)? See `transfer_supported`. |
| `effects.json` | How do time, throughput and [action quality](protocol/quality.md) differ? |
| `mechanism.json` | How do [first-block acceptance and target passes](protocol/mechanism.md) relate to elapsed time? |
| `hardware.json` | How much active MLX memory does loading the draft add? |
| `traces.json` | Do [step records and output IDs](protocol/traces.md) agree across controls? |
| `size.json` | What can [identical length features](protocol/size.md) hide across sizes? |
| `spans.json` | When do [argument boundaries](protocol/spans.md) become available? |
| `formats.json` | How does the gain change across [matched formats](protocol/formats.md)? |
| `milestones.json` | Which method reaches the [same output position](protocol/progress.md) sooner when IDs agree? |
| `transitions.json` | How does first-block acceptance change across [model sizes](protocol/progress.md#changes-across-model-sizes)? |
| `beyond.json` | Does DFlash passing the proposal boundary predict [smaller savings on the other repeat](protocol/progress.md#association-across-repeats)? |

The timing window covers prompt construction through synchronized host text. It excludes model loading, network latency, external tool execution and batching. Bootstrap intervals concern resampling these tasks. They cannot establish performance on other hardware or correctness of real actions.

### Check sensitivity to block order

After replay, run the [block-order diagnostic](protocol/order.md) on the CPU. Pass the rows and effects from the same replay and choose a new output file.

```sh
"$CPU" -B code/order.py --rows replay-1/derived/rows.jsonl --effects replay-1/derived/effects.json --out output/order.json
```

For each model and suite, `output/order.json` compares the original estimate with the estimate after omitting each block's first question across all methods and both repeats. Inspect `opposite_sign` and `changed_interval`, then read the paired differences under `models → model → suite → change`. This secondary check leaves the primary estimates and forecast decision unchanged.

### Follow rejected proposals

The [rejection diagnostic](protocol/refusals.md) compares DFlash with a deliberately misplaced stop token, then compares that control with the structural proposal. It covers all graph and SQL tasks. The original study introduced this check after inspecting Llama. Run it after completing the replay, using the raw blocks from the same acquisition.

```sh
"$CPU" -B code/refusals.py --input replay-1/derived --raw raw --out output/refusals.json
```

Start with `models → llama_8 → graph_csv → D-R`. Compare `all` with `rejected` and `matched`. Only the last subset requires the same observed path after the first correction. Check `pairs` and `questions` before interpreting the three parts of the latency difference. A cheaper first verification can still leave more work for later passes.

### Check which BFCL calls can earn credit

The [BFCL eligibility diagnostic](protocol/eligibility.md) checks whether the references and schemas admit a correct answer under the local scoring rules. Run it on the CPU with the same replay files as above.

```sh
"$CPU" -B code/eligibility.py --rows replay-1/derived/rows.jsonl --effects replay-1/derived/effects.json --out derived/eligibility.json
```

In `derived/eligibility.json`, compare `models → model → all` (658 calls) with the `ok` (656 calls) and `strict` (632 calls) subsets. Each pair reports the difference under `subset_minus_all` in the two subsets. The diagnostic keeps both repeats and leaves the primary analysis unchanged. It needs no files from an earlier study.

## 6. Optional calibration on eight examples

The [calibration analysis](protocol/calibration.md) reuses the paired generations. It never runs the decoder. Only the owner of the acquisition Mac should measure CPU selection costs. Do this once on the same idle Mac **after all 664 blocks and a successful replay**. The command checks the replay, pilot hardware and saved lists first. Keep the resulting receipt in `prep/`.

```sh
"$CPU" -B code/choice_cost.py --check
"$CPU" -B code/choice_cost.py --rows replay-1/derived/rows.jsonl --measure prep/choice-cost.json
```

With the receipt, recompute the comparison on any CPU using the same run and a completed replay. Use a fresh destination each time. Repeating the analysis does not require another timing measurement.

```sh
"$CPU" -B code/calibrate.py --rows replay-1/derived/rows.jsonl --cost prep/choice-cost.json --out output/calibration
```

`output/calibration/calibration.json` contains the fold choices, selection costs and outcomes. The CSV next to it reports all 64 model–suite combinations against five policies with zero and measured decision costs. Compare `saved_ms`, `break_even`, `lost` and `gained` together. An empty break-even field means there was no positive mean saving. The estimates exclude service startup, tool execution and batching.

## 7. Optional evaluation of the history rule

This is a **secondary analysis**. The original study proposed it after inspecting the source data and part of holdout B, before inspecting individual results for A and C. A new run fixes [the history protocol](protocol/history.md) and its code before the first block. Its four checks leave the [primary forecast decision](protocol/prediction.md) unchanged.

Finish sections 5 and 6 first. On the same idle acquisition Mac, the owner can time the one-off setup for the four selectors below. This command checks the completed replay, the lookup cost and the saved calibration. It uses existing records without generating more responses.

```sh
"$CPU" -B code/history_cost.py --rows replay-1/derived/rows.jsonl --measure prep/history-cost.json
```

Keep both cost receipts and `output/calibration/calibration.json` for subsequent analysis on any CPU. Use the same run and a fresh output directory. Both history commands accept `--cost` and `--calibration` if you chose different file names in section 6.

```sh
"$CPU" -B code/history.py --rows replay-1/derived/rows.jsonl --setup-cost prep/history-cost.json --out output/history
```

- `history.json` reports 24 model–suite combinations and 96 fold decisions on Gemma 4 and Llama 3.1. It compares the history rule with a length-only rule, two timing rules (`timed8` and `timed32`), constant methods and the original forecast. Read the action and strict-score losses alongside the timing estimates.
- `history.csv` contains the 144 comparisons, six per model and suite. The two-sided intervals in this table describe individual combinations.
- `history-checks.csv` copies the four pooled comparisons from the JSON report. `history_supported` requires a strictly positive one-sided 95% lower bound on mean savings against both DFlash and SchemaFirst in both A and C. These contrasts include the lookup cost. Setup cost is accounted for separately.

## Scope and licenses

The [MIT license](LICENSE) covers this project's original code and documentation. The implementation depends on [Z Lab's DFlash](https://github.com/z-lab/dflash/tree/1a3834c3bcadca24a3b996ef102ec8dd957514a0), published under its own MIT license. The runtime pins that revision and checks its MLX implementation. The [BFCL inputs](input/README.md) have separate Apache 2.0 terms. The custom prompts and scorer yield local results only.

Review the [model inventory](models.md) and each checkpoint's terms before downloading or using it. Both pinned Gemma 4 12B snapshots lack explicit license labels. Llama 3.1 has its own Community License and Acceptable Use Policy. This package does not grant rights to any external weights or data. Keep generated files, caches and logs local.
