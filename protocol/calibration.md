# What does it cost to choose a method from eight examples?

This optional descriptive analysis asks when a one-time local calibration pays for itself. It assumes both models, a fixed output format and representative examples are available. The [primary transfer decision](prediction.md) stays unchanged. Each graph representation and each SQL projection condition counts as a separate suite. The frequency of these formats in a deployed service is unknown.

## Fix the lists before the first block

Use the same four connected-component folds as the [forecast](prediction.md) and all eight models. For each suite and held-out fold f, select eight distinct groups from the other three folds. Represent a group by the lexicographically smallest task ID in that suite and group. Sort eligible groups by SHA-256 of the UTF-8 string `886309:i:f:g`, with decimal list index i and zero-based fold f without leading zeros, and group name g. Take the first eight. Reuse the groups across model sizes and representations of the same domain. List 0 is primary. Lists 1 through 100 measure sensitivity.

[Secondary initialization](../code/secondary.py) fixes all 3,232 lists in `prep/calibration.json` after the primary ledger and before any scheduled block. Each replay recomputes the selection from public group labels. Preserve the lists and their receipt with the run. The original study declared this analysis during source collection, before examining the holdout. A new series declares it before collection starts.

## Select a policy

For a model, suite and held-out fold, reuse the 32 measured generations on the eight selected questions. Each has two DFlash (D) and two SchemaFirst (S) runs. Choose S only if its total time is strictly smaller. Apply that one choice to both repeats of every question in the held-out fold. Never filter by correctness or select a favorable list. The analysis requires no new generations.

Compare against always D, always S, the sign of the sealed ridge forecast and two retrospective references.

- A single constant across all 7,952 model–task pairs minimizes total elapsed time. Larger suites and slower tasks have greater influence.
- A constant per model and suite minimizes its total time across all questions. A fold-specific or individual choice can beat this constant.

## Measure selection cost separately

First compare the selected paired times assuming zero decision cost. Then add the in-memory choice cost per attempt. The acquisition host's owner runs [the CPU measurement](../code/choice_cost.py) separately after all generation and a successful [replay](../README.md). It checks the complete replay, accepted blocks, pilot hardware, memory and OS. It loads no weights. The CPU model comes from this run's pilots. Keep the resulting cost receipt for later analysis on any CPU.

Assume rules and token lengths are in memory. Calibration looks up the decision for the model and suite. The forecast computes its features and applies the saved fold-specific ridge fit from prompt length, proposal length and width. Neither path uses a reference answer. When the forecast chooses D, add the full proposal preparation time from the matching S run, `ready_ns − prepare_ns`. S already includes that work. Charge common request handling only once.

Use the same ordered 7,952 inputs for both rules. After two full warmups, save 50 paired traversals, alternating the order of the two rules. Validate every decision against independently obtained expectations. Divide each elapsed time by the number of inputs. Report the median and linear 5th and 95th percentiles. Include iteration and function calls without subtracting an empty loop. Round the saved median to whole nanoseconds for [analysis](../code/calibrate.py). The model assumes serial execution. It excludes labeling, example storage, loading weights, fitting regression, service startup and locating a suitable fit.

## Break-even point and uncertainty

For each model, suite and fold, let C be the sum of all 32 calibration generation times and Δ the average saving per future request relative to a reference policy. If Δ is positive, the number of additional requests to recover C is `ceil(C / Δ)`. Otherwise there is no break-even point. For one model and suite, divide the weighted mean calibration cost by the weighted mean saving. Give each fold weight proportional to its evaluation question count in both means. Never average break-even counts across folds or suites. Four folds evaluate a procedure that runs once per deployment.

For the 100 additional lists, report variability within each model and suite, the fraction with positive savings, the number of S choices and agreement with list 0. Use linear 5th, 50th and 95th percentiles. This describes sensitivity to example selection at fixed measured times. For each primary-list comparison, use 20,000 [paired component resamples](measurement.md), conditional on the selected policies without repeating calibration. Do not assign an interval to the break-even count.

Track strict successes, losses and gains, identical output IDs, pairs with two parsed actions, differences between them and cases where only one method parses. Include incomplete outputs. Compare strict outcomes, tokens and actions with greedy autoregression too. Quality losses can outweigh time savings. The estimates concern new tasks on this device within the same series. They do not establish stability across days or live service performance.
