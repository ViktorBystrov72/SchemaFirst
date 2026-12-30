# SchemaFirst

**[Explore the interactive results](https://viktorbystrov72.github.io/SchemaFirst/)** · [Paper in English](docs/pdf/schemafirst-transfer-en.pdf) · [Статья на русском](docs/pdf/schemafirst-transfer-ru.pdf) · [Reproduce the study](REPRODUCING.md)

SchemaFirst uses the name and argument schema of an already selected tool to propose the first block of a call. The target model checks that proposal, then [DFlash](https://arxiv.org/abs/2602.06036) drafts the rest. This can save a draft-model pass. It can also cost time if DFlash would have correctly predicted a longer prefix.

## Try it without a model

With CPython 3.12, preview a proposal for a [selected MCP tool](examples/weather.json) using only the standard library.

```sh
python3.12 -I -B -S example.py --mcp-tool examples/weather.json --request 'Weather in Lima?'
```

The proposed prefix is `{"name": "weather", "arguments": {"city": "`. The target still has to infer the city. In the [decoder](code/engine.py), a different first token sends the request straight to DFlash. Otherwise the target keeps only the matching part of the proposal and corrects the first mismatch. The preview makes no network request and executes no tool.

[Run the model example](REPRODUCING.md#3-compare-one-example-on-apple-silicon) · [Use your own tool schema](REPRODUCING.md#preview-a-selected-mcp-tool)

## What we measured

We ran 63,616 generations on an Apple M5 Max with one request at a time. Each model received 658 single-function BFCL tasks, 48 graphs in five formats and 48 SQL tasks in two variants. Four methods and two repeats were paired within each task. The measurement covers prompt preparation through decoded text. It excludes weight loading, network latency and execution of tools or SQL.

On the **658 selected-tool tasks**, the table shows mean milliseconds per request, including unsuccessful responses. Throughput gain is `100 × (mean DFlash time / mean SchemaFirst time − 1)`. Intervals are descriptive 95% paired bootstrap intervals over related tasks.

| Target | Autoregression | DFlash | SchemaFirst | Throughput gain vs DFlash |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 309.11 | 107.46 | 102.01 | +5.34% [4.71, 6.02] |
| Qwen3.5-9B | 536.25 | 201.05 | 190.61 | +5.48% [4.50, 6.47] |
| Qwen3.5-27B | 1,565.28 | 616.75 | 611.09 | +0.93% [0.01, 1.83] |
| Gemma 4 12B | 840.88 | 318.66 | 293.14 | +8.71% [7.69, 9.74] |
| Gemma 4 31B | 1,890.27 | 718.16 | 683.39 | +5.09% [4.48, 5.69] |
| Llama 3.1 8B | 456.44 | 374.49 | 334.88 | +11.83% [11.09, 12.56] |
| Qwen3-4B | 298.38 | 123.87 | 109.50 | +13.12% [12.31, 13.94] |
| Qwen3-8B | 478.77 | 207.32 | 181.69 | +14.11% [13.22, 15.03] |

The small gain on Qwen3.5-27B was sensitive to [block order](protocol/order.md). Omitting the first task in each block left 603 tasks and a mean saving of 4.14 ms with a 95% interval of −1.58 to 9.72 ms.

Across all 64 model and task combinations, SchemaFirst reduced mean time in 47. The interval for time saved was positive in 39, negative in 11 and included zero in 14. For CSV, both Qwen3.5-9B and 27B accepted all four proposed positions. The 9B model saved 9.38 ms. The 27B model took 13.94 ms longer because its DFlash draft usually advanced further. The [forecast](protocol/prediction.md) failed the joint transfer criterion across families and formats.

DFlash and SchemaFirst produced identical token IDs in all 15,904 paired comparisons. Both differed from greedy autoregression in the same 146 pairs, with 24 losses and 28 gains under the [strict scoring rule](protocol/quality.md). Identical outputs can still contain incorrect arguments. This study uses custom prompts and scoring on two BFCL subsets.

[Download method summaries](docs/methods.csv) · [Paired comparisons](docs/pairs.csv) · [Forecast errors](docs/prediction.csv) · [Measurement protocol](protocol/measurement.md)

## Reproducing the study

- [Quick tests and CPU preparation](REPRODUCING.md#2-build-and-test-on-cpu) cover the input builder, tokenizers and experiment schedule.
- [Paired generation](REPRODUCING.md#4-run-the-full-paired-study) uses MLX and separately downloaded checkpoints.
- [Analysis on CPU](REPRODUCING.md#5-replay-the-analysis-on-cpu) uses the logs from your run. Recomputing confidence intervals requires per-request data. This repository ships only aggregate measurements.
- [Open the results page](https://viktorbystrov72.github.io/SchemaFirst/) or open `docs/index.html` locally. The interactive labels are in Russian. The paper and CSV columns are available in English.

## Attribution and licensing

Viktor Bystrov, *SchemaFirst and DFlash across Models and Output Formats*, ITMO project 886, 2026. AI assistants supported implementation, analysis and writing.

The original code and documentation are available under the [MIT license](LICENSE). See the [BFCL data sources](input/README.md), [model terms](models.md) and [dependency licenses](REPRODUCING.md#scope-and-licenses) before running the complete experiment.
