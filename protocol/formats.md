# Comparisons across formats

[formats.py](../code/formats.py) computes three descriptive left-minus-right contrasts for each model. They leave the [primary forecast test](prediction.md) unchanged.

| Contrast | Alignment within each of 48 pairs |
|---|---|
| Graph CSV − DOT | Same source graph, weights and edge order |
| Graph JSON − XML | Same source graph, weights and edge order |
| Fixed − variable SQL projection | Same city and threshold |

Check instance number and group. Twelve SQL pairs share user text. The remaining 36 differ in their requested columns or order. Report both subsets. Instructions differ in all pairs. The contrasts combine format, task, proposal and run conditions. They cannot isolate syntax alone.

Verify prompt length P and structural candidate count K after excluding the anchor against the public features. Report left-minus-right differences and counts of equal lengths. Equal K can conceal different IDs. Within each SQL pair the S candidate IDs agree.

Average both repeats per task. Savings equal DFlash (D) minus structural (S) mean elapsed time. Throughput gain equals `100 × (ΣD / ΣS − 1)` percent. For each contrast take the left estimate minus the right one, using percentage points for percentages. Recompute both ratios in every draw.

Count accepted candidates after the anchor in the first verification for D and S. Report S−D for matches and D−S for pass count. When S falls back to DFlash, use the actual first proposal. Separately report how often S itself was verified and how many of its own tokens matched, assigning zero on fallback. Give `strict` and `semantic` rates for all four methods using the [scoring rules](quality.md). Include errors and truncated outputs. No SQL is run.

Stratify graph tasks by edge count (2, 4 or 7), topology (path or cycle) and their intersection. Each format has 16 cases per length, 24 per topology and eight per intersection. These small subsets only characterize this sample.

Reuse 20,000 [paired component draws](measurement.md) from [effects.py](../code/effects.py), with seeds 886307 for graphs and 886308 for SQL. Keep each subset's sampled component counts and normalize by their sum. Omit empty draws and report the nonempty count. Use linear 2.5th and 97.5th percentiles for unadjusted descriptive intervals. Verify the source table digest and compare full estimates and available intervals against `effects.json`.
