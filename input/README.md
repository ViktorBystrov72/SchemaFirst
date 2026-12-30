# Rebuild the 994 transfer cases

Use CPython 3.12 and the standard library. Run these commands from the directory containing `input/`. The first command contacts GitHub. Both output directories must be new.

```sh
python3.12 -I -B input/build_inputs.py --download --cache "$HOME/.cache/bfcl-886" --out data
python3.12 -I -B input/build_inputs.py --cache "$HOME/.cache/bfcl-886" --out data-replay
python3.12 -I -B input/build_inputs.py --verify data
python3.12 -I -B -m unittest discover -s input -p 'test_*.py'
```

Without `--download` the builder works offline. With that flag it downloads missing files only. It checks the byte count and SHA-256 before caching and on every read. A mismatch stops the build. Choose a fresh cache to recover. The default cache is `~/.cache/schemafirst/bfcl/<revision>`. To populate it manually, save each linked file below under its listed cache name. The offline tests use generated fixtures. The `--verify` command checks both output files without opening the source cache.

## Pinned BFCL inputs

The four files come from the [Berkeley Function Calling Leaderboard dataset](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/README.md) at Gorilla revision `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`. Each cache name links to the exact bytes expected by [the builder](build_inputs.py).

| Cache name | SHA-256 |
|---|---|
| [BFCL_v4_simple_python.json](https://raw.githubusercontent.com/ShishirPatil/gorilla/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_simple_python.json) | `82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991` |
| [possible_answer_BFCL_v4_simple_python.json](https://raw.githubusercontent.com/ShishirPatil/gorilla/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/possible_answer/BFCL_v4_simple_python.json) | `90cd5bc653690ee8e459b5b3f3fc9458606f7f3fcbf795bb51b7dc581f8c86dc` |
| [BFCL_v4_live_simple.json](https://raw.githubusercontent.com/ShishirPatil/gorilla/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_live_simple.json) | `1af2ac87dca47556db7b7e37e51e28b459a38b594e3c7b3c792b4903598ca0c4` |
| [possible_answer_BFCL_v4_live_simple.json](https://raw.githubusercontent.com/ShishirPatil/gorilla/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/possible_answer/BFCL_v4_live_simple.json) | `fec9cfa9744a936f9126981e85a2023da1e63e273eafebc81923a1162fad70ce` |

## Reconstruction and checks

Each UTF-8 JSON Lines file has 994 records in the same ID order. Both use compact JSON and a final LF. Only `requests.jsonl` supplies prompts. Keep `answers.jsonl` separate for evaluation.

| File | Bytes | SHA-256 |
|---|---:|---|
| `requests.jsonl` | 716754 | `63583d99693f5827c8a046fbef16034bba4b6973ae81f2ddd47e3410266d1580` |
| `answers.jsonl` | 185779 | `a5847fa4a5f878be214e0c2431b5abefc312a7139d0ee4d135933be58f858fe3` |

- **BFCL** contributes all 400 Simple Python and 258 Live Simple cases. Join questions to references by ID. Preserve message order, property order and all reference alternatives, including empty lists. Recursively map schema types `dict`, `float` and `tuple` to `object`, `number` and `array`. Hash the normalized schema with sorted keys to obtain its group identifier.
- **Graphs** contribute 48 directed weighted graphs in five formats each, for 240 cases. A local random generator with seed 8862915 creates paths and cycles of length 2, 4 or 7. Each graph appears in DOT, CSV, XML, JSON and plain text with the same ordered edges.
- **SQL** contributes 48 city and weight pairs with seed 8862962. Each pair appears with a fixed and a variable column list, for 96 cases. References specify the columns, city and threshold. The builder executes no SQL or tool calls.

**Record order uses reference information.** To match the original files, the first 219 BFCL rows (166 Simple Python and 53 Live Simple) each have two required arguments of the same original scalar type with different, nonempty, single reference values. Booleans are excluded from this test. Within each of the two strata, Simple Python precedes Live Simple, then SHA-256 of `role-binding-v1:` followed by the ID sets the order. Neither the flag nor labels appear as fields in the requests. Do not use line numbers as model features or select a subset by taking the first rows. The measurement schedule sorts case IDs within each suite before shuffling.

## Licenses and scope

The original builder, tests and synthetic generators use the project's MIT license. The BFCL dataset card linked above specifies [Apache License 2.0](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/LICENSE). Credit Fanjia Yan et al., [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html), 2024. The [Live release](https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html) describes contributor-supplied requests. Keep the source cache and generated records out of the code release. If you redistribute BFCL material, include the Apache license, retain applicable notices and identify modified files as required by section 4.

These two BFCL categories provide one function per input. The experiment uses a custom prompt and scorer. Its results do not constitute an official BFCL leaderboard score. Graphs and SQL are synthetic tasks from this project.
