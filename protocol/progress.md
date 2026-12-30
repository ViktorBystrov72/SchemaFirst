# Can the neural draft pass the end of the structural proposal?

These [mechanism diagnostics](mechanism.md) reuse the paired measurements. The original study introduced them during holdout collection, after seeing the source runs on three Qwen3.5 models and sealing the forecasts. The CSV example for 9B and 27B was selected from those source differences. It is exploratory. The directional expectation below concerned the unseen holdouts. A fresh run fixes this entire protocol before its first block. No result in this analysis changes the [primary transfer decision](prediction.md).

## First verification

[Milestones](../code/milestones.py) compares DFlash (D) and SchemaFirst (S) on the same model, question and repeat. Number output positions from one. The first token is the anchor. K is the length of the structural proposal after removing the anchor. It fits in the first verification budget. The log records the actual proposal, the number A of accepted candidates and the number of IDs emitted, including a correction or bonus token when applicable. Check emission counts against the step log, allowing for an accepted EOS.

Exclude pairs from the acceptance decomposition in this order.

1. D and S produce different anchors.
2. Either method stops on the anchor.
3. S falls back to D without verifying the structural proposal.

For each remaining pair, and again for the totals, check the identity

```text
A_S − A_D = max(K − A_D, 0) − max(A_D − K, 0) − (K − A_S).
```

The first term is the largest possible gain if S matches in full. The second counts positions accepted by D beyond the end of S. The last counts missed positions in S. If A_D exceeds K, S cannot accept more candidates on that first check. It can still finish sooner. Proposal length alone cannot tell us how many tokens or passes were saved. Keep the classes A_D < K, A_D = K and A_D > K for every pair and each model–suite combination.

## Time to the same position

Let T(p) be elapsed time from the start of the measurement through the step that emits ID number p. Several IDs can appear in one step. Use the entire step without interpolation. If either output is too short, omit that estimate. Compare time at matched content only for pairs with an actual S check and identical output IDs including EOS. Report coverage. The overall latency comparison retains every pair.

- Compare the ends of the two first verification steps, even when they emitted different numbers of IDs. Also subtract each anchor time to isolate elapsed time for drafting or substitution and verification.
- Compare positions K + 1 and K + 2, determined before generation.
- Let p* be the larger cumulative output length after the first verification, including the anchor. Record how far each step overshoots p*. Verify that the D−S savings through p* and after p* add up to total savings on this same subset. When the two first steps end at the same length, compare all subsequent step boundaries and DFlash proposals, ignoring timestamps.

## Changes across model sizes

[Transitions](../code/transitions.py) builds a 3 × 3 table of the D acceptance classes at two sizes. For Qwen3.5 9B and 27B on CSV, each of the 48 questions contributes two repeats, for a denominator of 96. Check input ID digests, lengths, block widths and structural proposals for equality across sizes. Count unavailable classes separately. In each cell report its count, mean D−S saving at each size and contribution to the difference in savings, larger minus smaller. Divide the sum of within-cell differences by the full denominator. Check that the contributions, including unclassified pairs, sum to the total difference for both milliseconds and passes.

Check the pinned token mapping before comparing IDs. Honor each tokenizer's own EOS set. For each method compare IDs with and without a terminal EOS, text and parsed actions. Repeat for all five within-family size pairs across three families and all eight suites. Count both directions in which different methods win at the two sizes, requiring the same strict orientation on the same question under both execution orders for a stable result.

## Association across repeats

[Beyond](../code/beyond.py) asks whether D accepting past K is associated with smaller savings in passes and full elapsed time when switching to S. A_D becomes observable only after generation. Its association with answer length, content and difficulty precludes a causal interpretation.

1. Pool the 36 distinct model–suite combinations in A, B and C of the [prediction plan](prediction.md). Report each split separately, plus the 12 source and 16 Qwen3 combinations as separate checks. Include only questions with a common D and S anchor and actual S verification on both repeats. No correctness, ID equality or length filter applies. A sensitivity analysis requires matching D and S IDs within both repeats.
2. Classify using one repeat and measure the outcome on the other. Then reverse the roles. Within each model, suite, direction and K, contrast mean saving for A_D ≤ K against mean saving for A_D > K, first group minus second. Expect positive contrasts for both N_D − N_S (target passes including prefill) and T_D − T_S (milliseconds). Weight each contrast across K and directions by `n₀ n₁ / (n₀ + n₁)`, using the two question counts. A missing group gives zero weight. Show directions separately and report combinations with no overlap as unavailable.
3. Weight estimable combinations equally. Report contrary examples and missing combinations. Support the pooled direction only if both estimates and both lower bounds of their two-sided descriptive 95% intervals exceed zero. Without estimable combinations or usable intervals the decision is unavailable. The pooled result alone cannot establish agreement everywhere.
4. Use 20,000 paired component resamples with [domain seeds and ordering](measurement.md). Preserve multiplicities across methods, models, representations and repeats. Recompute counts, weights and the mean over available combinations in every draw. Report usable draws and the distribution of the number of contributing combinations. Omit intervals when no draws contribute. A separate sensitivity analysis requires at least five different components in each class of the original stratum. It leaves the main rule unchanged.
5. Slower models can contribute larger differences in milliseconds. Also report the contrast in per-attempt `100 × (1 − S/D)`. Repeats on one host can be dependent. These associations cannot establish a model-size effect, independent step times or a usable pre-generation routing signal.
