# Paired measurement protocol

This source release repeats an eight-model transfer experiment specified on 29 December 2026. It creates a fresh local ledger. Its translated documentation and input hashes differ from those of the research workspace. The [primary decision](prediction.md) concerns prediction of full generation latency. Secondary diagnostics explain individual outcomes.

## Conditions

Use a single idle Apple silicon Mac on external power. Record CPU model, memory, macOS, Python and dependency versions. Use one active decoding process, one request at a time, greedy target choices and a fresh cache for each attempt. Each method shares the same target and tokenizer within a pair. The [model inventory](../models.md) lists eight target–draft pairs with 4-bit targets.

Use the same user message content for a task across models. Apply each model's chat template with a fixed date and thinking disabled where supported. Old experiments using native tool tags have a different wire format. This experiment expects a single JSON object for tool calls and a specified serialization for graphs or SQL. It never executes generated actions.

| Code | Operation after the target emits the first ID |
|---|---|
| `ar` | Generate one target token per pass. The joint process keeps both models resident. |
| `dflash` (D) | Draft a block with DFlash, then verify it with the target. |
| `schema` (S) | When the first target ID matches the proposal anchor, verify one structural block. Otherwise use D. Subsequent drafts always use DFlash. |
| `header` (H) | On BFCL, stop the proposal before the first argument key, subject to token alignment. |
| `wrong` (R) | For graph and SQL tasks, retain the real anchor and propose an EOS ID first, followed by the remaining S candidates. |

Each task gets AR, D, S and one control. The target accepts a contiguous matching prefix and emits its next choice if room remains. Stop at the first EOS, inclusive, or at the task budget. Accept a proposed EOS when it is the actual target choice. A prompt that immediately produces EOS has no verification pass.

The physical width includes the anchor. Use width 16, or 10 for Llama. Shrink near the output limit. Pad a short structural proposal to the same physical width and ignore target choices beyond its proposals plus one. Keep only the accepted path when restoring KV and recurrent states. The maximum prompt plus output budget on the pinned Gemma tasks is 948 tokens, within a 1,024-token attention window. Long-context cache wrapping is outside this design. See [engine.py](../code/engine.py) and the [quality protocol](quality.md).

## Scheduling and recovery

- Build 994 tasks per model. For each suite, sort IDs, shuffle and distribute all 24 permutations of four methods. BFCL has 27 complete cycles and ten additional distinct permutations balanced over positions after reversal. Every other suite has two cycles. Use Python `Random` seed 886305 plus the zero-based model index in [assets.py](../code/assets.py).
- Each block contains up to 12 questions. Reverse the complete assignment order for the second repeat, including the question order. There are 83 blocks per model and 664 blocks overall, for 63,616 assignments. Keep malformed, incomplete and slower answers.
- Run the source phase on Qwen3.5 4B, 9B and 27B. Its 201 blocks contain 19,248 assignments, including 9,624 D and S assignments. Fix the predictions and their checksums before starting the remaining 463 blocks. The two Qwen3 models are descriptive checks only.
- Warm each process on a separate prompt and clear free MLX cache buffers before every block. Preserve interrupted attempts. On restart accept only a complete, verified block with exactly one commitment marker. A failed block restarts from its first assignment. Do not repeat an accepted block for a more favorable time.
- Before freezing, require identical environments for all pilots. Keep a single series process. During the series, publish complete JSON files and source tables under new names only. Build and verify the complete prediction directory in a sibling staging area before renaming it. A process interruption can leave unused staging files. This design does not guarantee persistence after a power or storage failure.
- Fresh runs bind all supplementary protocols and the [calibration lists](calibration.md) before the first assignment. In the original study some secondary analyses were specified after source measurement began. They never change the primary decision. Each new run has its own protocol hashes, environment and times.

## Timing and memory

Elapsed nanoseconds start before message assembly and tokenization. The interval includes building the proposal, prefill, drafting, verification, text decoding and final device synchronization. Exclude model loading, data construction, scoring, hashing and disk writes. The log records the step source, proposed IDs without the anchor, target choices, consecutive matches, emitted count, verification width and elapsed nanoseconds. Prefill counts as one target pass. Record both time through the full answer and [time at the argument boundaries](spans.md).

Separate target-only and joint pilots check uncached AR prefixes, a DFlash reference generator, rejection, fallback and cache restoration on two artificial prompts. Measure active MLX allocation at each loading stage and the peak during each trial. These counters exclude free allocator buffers and differ from RSS and model file sizes. Compare pilot and trial memory separately. Thermal and load readings at block boundaries are snapshots.

## Estimation

Within a model and suite, align task and repeat. For times X and Y, positive savings favor Y. Report mean `X − Y` in milliseconds, throughput gain `100 × (ΣX / ΣY − 1)` and latency reduction `100 × (1 − ΣY / ΣX)` in percent. This describes serialized generation. It omits network latency, downstream calls, scheduling and batching. Report accuracy changes in percentage points and gains or losses against paired outcomes.

Give each task equal weight after combining both repeats. In each of 20,000 bootstrap draws, resample whole [components](prediction.md) within each domain, drawing the original number with replacement. Use PCG64 with seeds 886306 for BFCL, 886307 for graphs and 886308 for SQL, and lexicographic component order. Use the same multiplicities across models, methods, repeats and formats. Recompute ratios under each draw. Report two-sided 95% linear percentile intervals, descriptive and unadjusted across tables.

Compare sizes within a family using paired larger-minus-smaller differences. Changing model size can also change draft quality. When no component incurs a loss among n independent components, the one-sided 95% upper risk bound is `1 − 0.05^(1/n)`. That bound concerns a component with at least one loss. It does not certify that generated actions are correct.

See [mechanism](mechanism.md), [trajectory checks](traces.md), [paired formats](formats.md), [size diagnostics](size.md) and [first-block progress](progress.md). Optional [selection costs](calibration.md) and [history rule setup costs](history.md) are measured separately on the acquisition CPU after the full replay.
