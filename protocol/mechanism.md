# Where does the time go?

[mechanism.py](../code/mechanism.py) is a descriptive analysis of [paired measurements](measurement.md). It leaves the [forecast decision](prediction.md) unchanged. Match task and repeat within a model and suite. Positive X−Y means Y is faster. Compare D−S everywhere, D−H and H−S for tools, and D−R and R−S for graphs and SQL. D is DFlash. S, H and R are the [structural, header and wrong proposals](quality.md).

## Which pairs enter each comparison?

Compute differences per repeat, then weight tasks equally.

- `all` retains every pair, even without EOS.
- `same_ids` requires one output-ID hash across both methods and repeats.
- `common_ids` requires one hash across D, S and the control for both repeats. Check the identity D−S = (D−control) + (control−S) on a common population.
- `applicable` requires anchor agreement in all three branches and actual verification of S and the control in both repeats.
- For graphs and SQL, `rejected` further requires immediate rejection of R in both repeats. `rejected_ids` intersects this group with `common_ids`. In `both_rejected`, S also fails to match any candidate in both repeats. Count accepted EOS proposals separately.

The filters condition on measured outcomes. The estimates on those subsets need not apply to all tasks.

## First verification

Count consecutive matches, excluding the anchor and the extra target ID. `gain` is Y minus X. Compare `more`, `same` and `less` only when both first verifications occur without fallback. Separate a missing verification from fallback on anchor mismatch. Count additional matches only when gain is positive. In those same pairs report how often pass count fell or time rose and how many extra matches occurred with fewer passes. This cannot identify a specific token that eliminated a pass.

Label each repeat separately. Mark the task `mixed` if the two labels disagree. In `all` and `same_ids`, `longer_by_rounds` and `longer_by_positions` partition the tasks with longer matches in both repeats by changes in pass count and by match gain. For H−S distinguish identical proposals and actual acceptance beyond H. Check output hashes and recorded counters for identical H and S and for fallback. See also [complete step checks](traces.md).

## Symmetric decomposition

Let T be total elapsed milliseconds, N the number of target passes including prefill and C = T / N. Compute within every pair

```text
T_X − T_Y = (N_X − N_Y)(C_X + C_Y)/2 + (C_X − C_Y)(N_X + N_Y)/2.
```

The first term captures the pass-count contrast. The second captures average time per pass, including preparation, drafting, verification and decoding. It cannot isolate a kernel cost. The individual terms need not add across changes of baseline.

Also split elapsed time at input and proposal construction, the anchor, first verification and completion. A subgroup's contribution to the overall mean is its mean saving times its fraction of tasks. Only add groups from the same partition. Empty groups have no estimate. In `mechanism.json` start at `models → model → suite → D-S → all → total`.
