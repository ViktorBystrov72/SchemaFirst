# Does the first question of a block affect the comparison?

The original study added this diagnostic on 29 December 2026 after examining the source data and part of holdout B. A schedule check showed that reversing the order balances the four methods' positions within each question. It does not balance which method runs first after clearing the free MLX cache. DFlash (D) starts 166 of the 664 blocks and SchemaFirst (S) starts 174. Session warmup and cache clearing occur outside the request timer. New memory allocations during a request may still affect its duration.

For each model and suite, [order.py](../code/order.py) checks the recorded assignments against the schedule and reconstructs the original D−S time savings and throughput change. It verifies the estimates and interval limits against the same replay's `effects.json`.

For the sensitivity calculation, omit the **entire first question of every block** across all methods and both repeats. The same question runs last in the second repeat. The omission is independent of the starting method, elapsed time and answer quality. Also report D−S separately for each repeat and how each contrast changes on the remaining questions.

Use the same 20,000 paired component resamples and domain seeds as in the [measurement protocol](measurement.md). Within each draw, compute means and ratios with the respective denominators of the full and reduced samples. Subtract the full estimate from the reduced estimate within that draw. Report the number of draws with a positive denominator. A draw with no remaining observations cannot contribute to the reduced estimate or the paired change.

The output lists strict reversals of the mean savings sign in `opposite_sign`. The `changed_interval` list records changes among three labels for the two-sided 95% savings interval. An interval wholly above zero favors S, one wholly below zero favors D, and an interval touching or spanning zero receives `overlap`. These changes describe sensitivity to sample composition. Removing questions cannot isolate allocation cost. Keep all questions in the primary estimates and the [forecast evaluation](prediction.md).
