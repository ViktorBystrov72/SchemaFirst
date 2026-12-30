# When do the arguments become available?

[spans.py](../code/spans.py) compares AR with DFlash and DFlash with SchemaFirst on BFCL. This is a descriptive analysis, separate from [forecast transfer](prediction.md) and [action scoring](quality.md). There are 658 tasks × three methods × two repeats = 3,948 assignments per model. The header control stays outside this analysis.

## Elapsed time

O is the time of the step that first releases the opening brace of the `arguments` object. C marks the step releasing its closing brace. T ends with synchronized text. Each clock starts before building the request.

| Field | Value | Interpretation |
|---|---:|---|
| `before` | O | Through release of the opening brace |
| `span` | C − O | Between release of the two braces |
| `after` | T − C | From release of the closing brace through text completion |
| `through_end` | C | Through release of the complete arguments object |
| `full` | T | Entire attempt |

Check `before + span = through_end` and `through_end + after = full` in each answer and paired difference. Positive differences in milliseconds favor the second method. A single pass can emit both braces and nonempty arguments, producing a zero span. The first key or value may already be present at O, and the end of the call at C. When `arguments` precedes `name`, C can precede function identification. These timestamps describe availability at step boundaries. They cannot isolate the computation of one character, token or layer.

## Locating the braces

1. Check the primary ledger, sealed forecast, schedule, unique accepted attempt, step sizes, emitted IDs, elapsed times and [decoded text](../code/decode_audit.py). Inconsistent records stop analysis.
2. Require EOS and a single JSON object containing just a nonempty string `name` and an `arguments` object in either order. Reject duplicate keys at any level, nonfinite numbers, invalid UTF-8 strings and extra text. Accept JSON whitespace. Never filter on the expected name, argument types or reference values.
3. Parse the outer key and value boundaries in sequence. Braces inside strings, escaped content, nested arrays and nested objects cannot substitute for the outer delimiters of the value.
4. Remove the final stop ID. For each brace, take the exact prefix of the final text through that character, including whitespace. Decode consecutive prefixes of original IDs with special tokens preserved. The earliest decoded prefix starting with the required text identifies the token. Count it as ambiguous if the match later disappears. No re-encoding is needed. Mark `*_shared` when decoding just before and after the token does not yield the two exact prefixes that differ by the brace alone. Partial byte decoding can also produce this flag.
5. Map each token to its first emitting step using cumulative counts. Index characters, tokens and steps from one, including prefill. Ignore rejected, padded and other unused candidates. Use each trial's own timestamps.

## Selection and intervals

Classify each task once at the first applicable reason, considering all six outputs.

1. `unfinished` if any lacks a terminal ID.
2. `malformed` if any completed output lacks the required shape.
3. `ambiguous` if a boundary cannot be located uniquely.
4. `different_ids` if any of the six ID sequences differ, including the terminal ID.
5. `kept` for the shared `common` subset.

Also report overlapping causes and counts by method. For `zero_located` use all attempts of the method with both braces found. For `zero`, `same_token`, `open_shared` and `close_shared` use its attempts on the common subset. `positive` requires positive spans in all six answers. `with_zero` contains the remaining common tasks. `all` reports full latency on all 658 tasks. Fractions use a 0–1 scale and are undefined on empty denominators.

Average the two repeats equally. Resample all 550 original [BFCL components](prediction.md), including those with no retained tasks, 20,000 times with replacement. Use lexicographic ordering and NumPy PCG64 seed 886306. Share indices across models, methods and subsets. Divide by the actual sampled assignment count in each subset. Skip empty draws, record `valid_draws` and use linear 2.5th and 97.5th percentiles for descriptive 95% intervals. Suppress intervals for fewer than two contributing components. The included tasks may change across models. Subset differences cannot establish a model-size effect.

The [CPU replay](../README.md) writes `spans.json` and `span-rows.jsonl` with locations, timings and inclusion reasons. The rows omit text and reference values.
