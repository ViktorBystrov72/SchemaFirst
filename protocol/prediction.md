# Can the speed gain be predicted before decoding?

The primary question is whether one fixed model of prompt and proposal lengths generalizes to a different model family, a different format, and both together. S denotes the structural first block followed by DFlash. D denotes ordinary DFlash. The predictor estimates a timing contrast. It never selects the measured proposal.

## Source and holdouts

The source consists of the three Qwen3.5 models on the 658 single-function tasks and 48 instances each of graph CSV, JSON and DOT. These four suites give 802 tasks per model. The four held-out suites are graph XML, graph text, fixed-projection SQL and variable-projection SQL, with 48 cases each. The graph content recurs across representations. Both SQL suites use one table. Qwen3 was studied previously and is excluded from all fitting and primary decisions.

| Evaluation | Models | Suites | Model–task pairs |
|---|---|---|---:|
| Source, out of fold | Qwen3.5 4B, 9B, 27B | Familiar | 2,406 |
| A, new families | Gemma 4 12B, 31B and Llama 3.1 8B | Familiar | 2,406 |
| B, new formats | Qwen3.5 4B, 9B, 27B | Held out | 576 |
| C, both | Gemma 4 12B, 31B and Llama 3.1 8B | Held out | 576 |
| Descriptive check | Qwen3 4B and 8B | All | 1,988 |

Each pair includes two repeats of each method. Retain all scheduled attempts, including incorrect or truncated outputs, differences in token IDs and fallback to DFlash.

## Four folds by connected component

Build links from the requests alone. Two BFCL cases connect through the same complete normalized schema, including name and description. Sort object keys and retain array order. Messages also link cases by the same ordered roles and texts after Unicode NFKC normalization, case folding, whitespace collapsing and trimming. Graphs and SQL link by original instance number within their own domains.

Take the transitive closure. Four repeated BFCL questions connect distinct schemas, giving 550 BFCL components from 554 schemas, plus 48 graph and 48 SQL components. Use the lexicographically smallest ID in each component as its name. Within each domain order names by SHA-256 of the UTF-8 string `886303:` followed by the name. Assign the zero-based rank modulo four. BFCL fold sizes are 141, 176, 169 and 172. Each fold contains 12 graph instances and 12 SQL instances. Some function names recur under distinct definitions across folds, covering 43 names and 201 requests.

For each fold train on the other three source folds. Apply that fit to every model and representation of every task in the excluded fold. This prevents the same question, complete schema or original graph from contributing training times to its own prediction. Membership and weighted preprocessing are fold-specific.

## Target, predictors and baselines

Form `y = ln((D₀ + D₁) / (S₀ + S₁))` using the two positive elapsed times per method. Positive values favor S. For this pair, the throughput gain is `100 × (exp(y) − 1)%`. A mean log contrast has a different interpretation from the ratio of pooled times.

Let P be the token count of the complete prompt, W the verification width, L the proposal length after clipping to W and K = max(0, L − 1) the available positions after the anchor. Use exactly four features.

1. `ln(P)`
2. `ln(1 + K)`
3. `K / (W − 1)`
4. `K / √P`

Exclude model names, suite labels, observed anchor agreement, acceptance, pass count, output length, references and scores from this feature vector. Width is 16 on the source and 10 on Llama. Its effect cannot be isolated from family changes.

Give each model–suite cell equal total weight and each task within a cell equal weight. Rescale weights to sum to the training sample size. Standardize columns using weighted population means and standard deviations. A column with zero spread contributes zero at training and prediction. Minimize weighted squared residuals plus the sum of squared non-intercept coefficients. The penalty is fixed at one. Predictions are unbounded.

Use the same folds for five comparisons. The zero predictor assumes equal time. The constant is the weighted training median of y. The suite-specific median falls back to this constant for unseen formats. The remaining two regressions use only `ln(P)` or only K with the same ridge procedure. Choose the smallest median at which cumulative weight reaches half. For B and C the two median baselines coincide by construction.

## Primary decision

For each predictor compute mean `100 × |ŷ − y|`. Give equal weight to suites, families within a suite, models within a family and tasks within a model. In each comparison subtract the four-feature error from the baseline error. A positive difference favors the four-feature predictor.

Keep fits and forecasts fixed. Draw 20,000 paired bootstrap samples of whole components with replacement. Use NumPy PCG64 seed 886304 and a single stream in BFCL, graph and SQL order. In each domain sample the original number of components from lexicographically ordered names. Reuse multiplicities across every method, model, format and test. Renormalize by the number of sampled tasks per model and suite. Use linear quantiles.

**Support general transfer only if the fifth percentile of the error improvement is strictly positive against every baseline in A, B and C.** All 15 conditions must hold. Each boundary is one-sided at 95%. This conjunction is a single requirement. Individual intervals give no independent discovery claims. Uncertainty is conditional on these models and forecasts. It excludes refitting and the selection of new model families.

Report sign agreement, frequency of choosing S when `ŷ > 0` and the gain against always D and always S. Routing reuses both repeats of the selected measured method for each task and compares pooled times. It assumes zero overhead. This does not measure a live router or its action risk.

## Secondary checks

- Permute K within each model–suite cell 2,000 times, fixing the task, P, W, fold, fitted parameters and observed times. Recompute all three K-dependent features. Report the mean and 2.5th and 97.5th percentiles of the increase in error. A constant K gives exactly zero by construction. These summaries have no causal or confidence-interval interpretation. Permuting individual tasks breaks shared-schema dependence.
- Use one PCG64 stream with seed 886305 for cells with variable K, following `MODELS` and then `KNOWN + NEW` in [predict.py](../code/predict.py), with lexicographic task IDs. Keep the primary weights in aggregate errors.
- For Llama, compare against a presaved fit omitting the width fraction. Width still affects clipping. Split C into graph and SQL checks using the same bootstrap for descriptive intervals.

## Timing of disclosure

All 7,952 feature records are available for inference. Only the 9,624 source D and S assignments enter the fit. The source hash covers the sorted list of `[model, id, D₀, D₁, S₀, S₁]` rows as compact UTF-8 JSON without a final newline. Save coefficients, predictions and input hashes before any holdout measurements. Keep the digest of `output/prediction/SHA256SUMS` for verification. Scoring regenerates the fits and checks the complete bundle before assessing the holdout. Missing slots, duplicates, invalid times and changed inputs stop replay. See [measurement](measurement.md) and [the run commands](../README.md).
