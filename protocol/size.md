# What the length features cannot distinguish

[size.py](../code/size.py) is a secondary analysis of DFlash (D) and SchemaFirst (S) using all timed tasks and both repeats, regardless of correctness or ID agreement. It leaves the [primary prediction rule](prediction.md) unchanged.

## Matched inputs

Within Qwen3.5, Gemma 4 or Qwen3, require identical prompt-ID hashes, S proposals, prompt length P, available candidates K, width W, excluded fold and saved prediction on every task across sizes. A discrepancy stops the analysis. The wrong control may use different EOS IDs. Llama 3.1 has just one size and enters only the other analyses.

Analyze each family and suite separately. In aggregates give equal weight to suites, then families, then models and tasks. In A and C only Gemma 4 remains. B and the source use Qwen3.5. Describe Qwen3 across all suites and provide an overview of all three families across eight suites. The restricted holdout errors have a different denominator from the primary results.

## Lower bound on these observations

For each task and size compute `y = ln((D₀ + D₁) / (S₀ + S₁))`. Average the absolute deviations of `100y` from their within-task median across sizes. Any single prediction shared across these sizes has at least that much mean absolute error. With two sizes the bound is half the range. With three it is one third. This allows a different optimum for each task, even when another task has identical predictors. The bound includes noise in this table and cannot establish irreducible error on new runs.

Count tasks with strict preferences in opposite directions across sizes. A repeat-stable contradiction requires the same two sizes to retain opposite strict preferences in both repeats. Also count size–task pairs with a reversal across repeats and record ties separately.

## Cost of sharing a decision

Let Δᵢ = (D₀ + D₁ − S₀ − S₁)/2 be mean savings in milliseconds for size i. Compare the faster method pooled across m sizes with the best method chosen separately for each size after observing the task. Verify the difference per task and size by direct subtraction and by

```text
(Σ |Δᵢ| − |Σ Δᵢ|) / (2m).
```

For an equal relative weighting, replace Δᵢ by `100 × (1 − (S₀ + S₁) / (D₀ + D₁))`. Optimize the shared choice again under this criterion and report the cost in percentage points.

To test stability, pick the shared and separate methods on repeat 0 and evaluate on repeat 1, then reverse the roles. Choose D on ties. For normalized savings, use the D time of the respective repeat at each step. Report both directions and their mean. Positive shared-minus-separate time favors separate choices. This difference can be negative. Include constant D and S as baselines.

The choices assume zero overhead and access to prior measurements of the same task. The repeats use reversed order and may have correlated timing conditions. Use the same 20,000 [paired component draws](measurement.md) across sizes and formats, renormalizing task counts per draw. The descriptive 95% intervals omit day-to-day variation.
