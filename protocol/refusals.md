# What happens when verification rejects the first candidate?

This diagnostic uses the completed [measurement](measurement.md) and the same group draws as the paired timing tables. The original experiment added it after reading the Llama results. A new experiment with this package records the diagnostic code and protocol before collecting the first block. It has no role in fitting the predictor or deciding whether a transfer test passes.

## Comparisons

For each of eight model pairs and seven graph or SQL tasks, compare both D minus R and R minus S. D uses the first diffusion draft. R replaces its first candidate after the actual anchor with a stop token and retains the rest of the structural proposal. S verifies the structural candidates only if its proposed anchor matches. Positive differences mean that the method on the right saves time.

For each comparison, report three subsets.

- `all` contains every attempt, including a stop on the anchor, a fallback to D and responses that hit a length limit.
- `rejected` requires both methods to have tried their respective proposals and accepted zero candidates in the first verification. A fallback to D in the S branch is ineligible.
- `matched` also requires identical anchors, actual verification widths, corrections, counts of emitted tokens in the first verification, final token IDs, stop flags and subsequent steps. For each subsequent step compare the source, candidates, target choices, accepted and emitted counts, and physical width. Ignore the clock and the discarded tails of the first two proposals.

`mismatches` counts failing conditions among double rejections. They can overlap. `pairs` counts eligible comparisons across both repeats. A question qualifies for a timing estimate only if both of its repeats qualify. `faster_pairs` counts individual positive timing differences, and `faster_both` counts questions with two positive differences.

## Time components

- `before_ms` runs from the start of preparation to the first emitted token, including the initial target pass.
- `check_ms` runs from that boundary to the end of the first verification. It includes neural drafting where applicable and is zero if the anchor ends the response.
- `after_ms` is the remaining time through text decoding and synchronization.

The sum of the three differences equals `saved_ms` before rounding. `rounds` gives the difference in target passes including the initial pass. Report two-sided 95% descriptive intervals from 20,000 paired group resamples of the 48 original groups in each domain. Reuse the [measurement seeds and ordering](measurement.md). Discard empty draws for a subset and report the usable count. A single question has no interval. Empty subsets have no estimate.

Conditioning on the two outcomes limits interpretation. Even with equal observed steps, verification time includes scheduling, data movement, cache operations and synchronization. The trace does not identify individual kernel costs or establish equality of hidden states.

## Run after replay

Choose an unused output path. Keep the full replay, acquisition ledger, raw blocks and protocol together. This command runs entirely on the CPU.

```sh
"$CPU" -B code/refusals.py --input replay-1/derived --raw raw --out output/refusals.json
```
