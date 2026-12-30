# Which BFCL calls can earn credit?

The original study added this retrospective check after examining the source data and part of holdout B, during collection for Gemma 4 12B and before examining holdouts A and C. It leaves the original scores, denominators, forecasts and selection rules unchanged.

## Determine eligibility from the inputs

The [local scorer](quality.md#tool-calls) evaluates 658 single-function requests. A call must supply every field required by the schema and every reference field whose alternatives exclude the empty string. It can omit other fields. An empty list of alternatives `[]` offers no value. The list `[[]]` offers one value, an empty array.

- **Reference credit** (`ok`) requires a permitted value for every field the call must supply. The scorer checks the function name and compares values with their types.
- **Strict credit** (`strict`) also requires a permitted value that satisfies the schema for each such field. Every root schema here specifies an object with no enumeration at the root. The local validator checks the fields individually.

The [diagnostic](../code/eligibility.py) constructs example calls and verifies them with the full local scorer. A passing example proves that a qualifying call exists if response length is unrestricted. It says nothing about whether a model can produce it, whether it fits the token budget or whether an external service would accept it.

## Recompute paired effects

The requests and reference answers alone determine the two subsets. Of the 658 requests, 656 admit a reference match and 632 admit strict credit. The diagnostic rejects any observed credit that conflicts with these sets. For each model size, compare autoregression with DFlash, DFlash with SchemaFirst and the shorter header with SchemaFirst. Report elapsed time savings, throughput change and the change in reference and strict credit. Count how many paired outcomes gain or lose credit. Keep both attempts for every method regardless of the score, both on all 658 questions and on each subset.

Use the same 20,000 paired draws of all 550 BFCL groups as in the [measurement protocol](measurement.md). In each draw, divide totals by the number of included questions weighted by their group multiplicities. For a change in effect, subtract the full-sample estimate from the subset estimate within the same draw. No subset depends on measured outcomes.
