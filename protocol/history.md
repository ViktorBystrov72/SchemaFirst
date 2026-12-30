# Choose from eight DFlash logs without running SchemaFirst

**Secondary analysis.** The original study proposed this check after inspecting the source runs, Qwen3.5 27B in holdout B and [first-block progress](progress.md). The contrast between 9B and 27B on CSV motivated the question. Gemma acquisition had begun and aggregate block durations were visible. The protocol preceded inspection of individual Gemma and Llama times, forecast errors and responses. This analysis leaves the [primary transfer criterion](prediction.md) unchanged. In a fresh run the local ledger fixes this protocol and code before the first scheduled block.

## Available information

A service already uses DFlash (D) and can construct a SchemaFirst (S) proposal for a known tool or format. For each of eight earlier requests, retain the exact proposed IDs clipped to the verification width, the actual emitted D IDs and the number of candidates accepted at the first D verification. Both sequences include the anchor. Keep enough emitted IDs to cover the proposal, or the entire shorter output including a terminal EOS when present. Text alone cannot supply the original token boundaries and acceptance count. The service can choose before decoding any part of the next request. Reuse the same decision for the same model, drafter and format until recalibration.

Evaluate A and C only, with two Gemma 4 sizes and Llama 3.1 across eight suites, giving 24 combinations. A covers BFCL, CSV, JSON and DOT. C covers XML, edges as sentences and both SQL projections. Reuse the [calibration lists](calibration.md) and the four grouped folds. Each held-out fold gets eight other groups. List 0 is primary and lists 1 through 100 measure sensitivity. Never select examples by speed or correctness. Use only the first D repeat of each calibration question to choose. Evaluate both repeats of every held-out question. This models historical examples from disjoint groups in one series. Their collection can occur after the held-out requests.

## Rule and diagnostics

Let K be the number of proposed IDs after the anchor. For each example, use the actual number A_D accepted in the first D verification. Ignore the example if the anchors disagree or D stops on its anchor. Otherwise count L consecutive matches between the S proposal and the emitted D IDs after the anchor, up to the first mismatch, exhaustion of the response or K positions. Use emitted IDs across as many D steps as needed, including EOS. Discard unverified draft positions. L estimates how many S candidates the target would have accepted.

**Select S if at least one example is eligible and the sum of L − A_D over eligible examples is nonnegative. Otherwise select D.** A tie favors S on the assumption that skipping one neural draft may help. This is a hypothesis. Neither L nor A_D for the new request is available. The [rule](../code/history_policy.py) sees no times, labels, scores, S outcomes or other repeats.

The length control replaces L with K under the same eligibility and threshold. Since L ≤ K, using matches can only cancel some S decisions. Check that property on all 101 lists. Count disagreements and report their timing effects, including regressions.

For both repeats in both families, separately compare L with the actual S acceptance. Report applicability mismatches, exact reconstruction and mean absolute error where both apply. Include the subset with different output IDs. For diagnosis only, compare the rule to a decision based on observed S minus D acceptance, requiring identical actual anchors, both verifications and an actual S check. This comparison never supplies a routing input.

## Comparators and costs

- Always D and always S retain their observed times, including fallback when the S anchor differs.
- Use the sign of the sealed four-feature forecast and the [32-generation calibration](calibration.md) on the same eight questions.
- Compare the length control and an eight-generation timing rule. The latter compares the sum of the first D repeat with the sum of the first S repeat on the first four questions of the same list. A timing tie favors D.
- Compare with greedy autoregression for quality only. Neither the header nor the wrong proposal enters the choice.

The main contrast uses full latency per subsequent request, including one in-memory lookup for each table policy. Take the lookup cost and the ridge computation cost from the saved choice-cost receipt. Charge proposal preparation when the forecast discards it and selects D, as in the [calibration protocol](calibration.md). Use the same choice for both repeats. Also report zero decision overhead.

Treat setup separately. In the archived scenario, charge preparation of eight proposals and one decision over the stored D records. Estimate preparation from the corresponding first S repeats using `ready_ns − prepare_ns` only after fixing decisions. In the fresh scenario add the full time of the eight first D runs. Apply the same scenarios to the length control. The timing controls pay for 8 or 32 full generations plus aggregation in memory. The forecast parameters are already loaded. Exclude label acquisition, log maintenance, disk I/O and training.

After all generation, complete the [replay and calibration](../README.md). Only the owner of the idle acquisition host measures [setup cost](../code/history_cost.py). Give each of the four rules two warmups, then 50 full traversals of the 96 primary-list cases in memory. Alternate forward and reverse rule order. Check every decision on every traversal. Divide each elapsed duration by 96. Save the raw durations, median, linear 5th and 95th percentiles and median rounded to whole nanoseconds. Include call overhead and charge proposal preparation separately.

For each model and suite, weight fold setup costs by the number of evaluation questions. Use [the calibration formula](calibration.md) for the break-even request count against always D and always S. It is undefined for nonpositive savings. Never average break-even counts across combinations. For each comparator, include setup on both sides when computing total savings over 100, 1,000 and 10,000 new requests. Positive savings favor the history rule.

## Four conditions

[Analysis](../code/history.py) sets `history_supported` only if **all four one-sided 95% lower bounds exceed zero**. Compare mean milliseconds saved against D and against S, each on A and C. Include lookup cost and exclude one-off setup cost. This checks direction without a minimum effect size. Also report normalized savings per combination as `100 × (mean baseline time − mean history time) / mean baseline time`. Other scenarios and comparisons are descriptive.

Weight suites equally, then families within suite, sizes within family and questions within size. Use 20,000 paired component resamples with replacement, following the [forecast](prediction.md). Use one PCG64 stream with seed 886304 in BFCL, graph and SQL order. Recompute within-model and within-suite weights at every draw. Keep component multiplicities shared across repeats, methods, formats and models. Hold decisions fixed. The one-sided bound is the 5th percentile. Descriptive two-sided limits are the 2.5th and 97.5th percentiles. Use linear quantiles. For the 100 auxiliary lists report the distribution of savings and choice frequencies without selecting a winner.

Keep every scheduled response. Compare the policy with D, S and greedy autoregression on identical IDs, missing EOS, strict credit, losses and gains, different actions when both parse, and cases where only one parses. Mention any strict loss explicitly. A positive timing result cannot establish action equivalence. The evaluation concerns new requests in the same series. It leaves changes to the service, environment, data and model weights untested.
