# Run-level descriptive statistics and policy differences

This report summarizes existing results only. No new model fitting, agent search, paid call, or seed was added.

## What the mean and standard deviation mean here

Each final agent policy/dataset cell has one evaluation seed (42). Its arithmetic mean equals its individual observed score. A sample standard deviation requires at least two independent run observations and is reported as unavailable, not zero. The grouped KC1 sensitivity track also has one partition and one model seed. Validation and test scores, datasets, local replays, individual test rows, and the two KC1 tracks are never pooled as repetitions.

Development schedules have three stored seeds per development dataset/schedule/fold; their genuine across-seed means and sample SDs are reported in a separate section. They do not supply uncertainty for the four final policies. No confidence intervals, significance tests, or claims of a reliable policy ranking are inferred from n=1.

## Original agent pilot: individual scores and means

For each row, seed=42 and n=1; the displayed mean is also the individual-run score. Housing uses RMSE in $100,000 units (lower is better); the classification datasets use accuracy (higher is better). All final metrics were independently computed from predictions.

| Dataset | Policy | n | Validation mean / individual | Validation SD | Test mean / individual | Test SD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| california_housing | aide_capped | 1 | 0.426174 | — | 0.416369 | — |
| california_housing | equal_allocation | 1 | 0.441275 | — | 0.432552 | — |
| california_housing | fixed_schedule | 1 | 0.413181 | — | 0.404648 | — |
| california_housing | budget_aware | 1 | 0.409501 | — | 0.399548 | — |
| credit_g | aide_capped | 1 | 77.50% | — | 72.00% | — |
| credit_g | equal_allocation | 1 | 78.00% | — | 72.00% | — |
| credit_g | fixed_schedule | 1 | 79.50% | — | 73.50% | — |
| credit_g | budget_aware | 1 | 80.00% | — | 72.00% | — |
| kc1 | aide_capped | 1 | 86.73% | — | 86.26% | — |
| kc1 | equal_allocation | 1 | 86.49% | — | 86.49% | — |
| kc1 | fixed_schedule | 1 | 85.78% | — | 85.78% | — |
| kc1 | budget_aware | 1 | 86.49% | — | 85.78% | — |

## Original test score differences versus capped AIDE

Difference is policy minus AIDE. Negative Housing RMSE differences are favorable; positive accuracy differences are favorable. Classification differences are percentage points, not relative percentages. Every comparison uses one matched seed; SD of paired differences is unavailable.

| Dataset | Policy | Difference versus AIDE | Unit | Matched seeds | Difference SD |
| --- | --- | ---: | --- | ---: | ---: |
| california_housing | equal_allocation | +0.016182 | RMSE_$100000 | 1 | — |
| california_housing | fixed_schedule | -0.011721 | RMSE_$100000 | 1 | — |
| california_housing | budget_aware | -0.016821 | RMSE_$100000 | 1 | — |
| credit_g | equal_allocation | +0.00 | percentage_points | 1 | — |
| credit_g | fixed_schedule | +1.50 | percentage_points | 1 | — |
| credit_g | budget_aware | +0.00 | percentage_points | 1 | — |
| kc1 | equal_allocation | +0.24 | percentage_points | 1 | — |
| kc1 | fixed_schedule | -0.47 | percentage_points | 1 | — |
| kc1 | budget_aware | -0.47 | percentage_points | 1 | — |

The full pairwise CSV includes all six policy pairs, all available shared metrics, and separate validation/test comparisons. These are descriptive score differences; the same seed label does not guarantee identical provider sampling between policies.

## KC1 original-split test diagnostics

Positive means defective=True. Each metric has one observation; all sample SDs are unavailable. The majority reference is determined from training labels, predicts no defects, and is not an extra agent run.

| Policy/program origin | Accuracy | Balanced accuracy | Defect recall | Defect F1 | Accuracy minus majority (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| aide_capped | 86.26% | 61.68% | 26.15% | 0.3696 | +1.66 |
| equal_allocation | 86.49% | 62.45% | 27.69% | 0.3871 | +1.90 |
| fixed_schedule | 85.78% | 57.62% | 16.92% | 0.2683 | +1.18 |
| budget_aware | 85.78% | 60.14% | 23.08% | 0.3333 | +1.18 |
| training_majority_reference | 84.60% | 50.00% | 0.00% | 0.0000 | +0.00 |

## KC1 grouped sensitivity test diagnostics

Positive means defective=True. Each metric has one observation; all sample SDs are unavailable. The majority reference is determined from training labels, predicts no defects, and is not an extra agent run.

| Policy/program origin | Accuracy | Balanced accuracy | Defect recall | Defect F1 | Accuracy minus majority (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| aide_capped | 85.07% | 62.23% | 29.23% | 0.3762 | +0.47 |
| equal_allocation | 85.78% | 60.77% | 24.62% | 0.3478 | +1.18 |
| fixed_schedule | 85.07% | 54.68% | 10.77% | 0.1818 | +0.47 |
| budget_aware | 86.02% | 60.91% | 24.62% | 0.3516 | +1.42 |
| train_majority_reference | 84.60% | 50.00% | 0.00% | 0.0000 | +0.00 |

This is local retraining of frozen selected programs on the saved grouped split, not a new allocation-policy search. Its validation and test metric summaries are separately identified in the CSV/JSON; it is not a second seed of the original experiment.

## Development schedule means and sample standard deviations

Each row uses development seeds 42, 43, and 44 on one fixed original data split (n=3). The held-out target names the schedule-selection fold; the development dataset supplies the metric. SD uses denominator n−1. These are saved development validation metrics extracted through AIDE feedback, possibly rounded in the original execution output, not independently recomputed test scores.

| Held-out target | Development dataset | Candidate schedule | n | Mean validation metric | Sample SD |
| --- | --- | --- | ---: | ---: | ---: |
| california_housing | credit_g | front_loaded | 3 | 79.67% | 0.29 pp |
| california_housing | credit_g | refinement_reserved | 3 | 79.00% | 0.87 pp |
| california_housing | credit_g | uniform | 3 | 79.50% | 0.50 pp |
| california_housing | kc1 | front_loaded | 3 | 86.33% | 0.49 pp |
| california_housing | kc1 | refinement_reserved | 3 | 86.41% | 0.13 pp |
| california_housing | kc1 | uniform | 3 | 85.54% | 1.08 pp |
| credit_g | california_housing | front_loaded | 3 | 0.421840 | 0.005352 |
| credit_g | california_housing | refinement_reserved | 3 | 0.416680 | 0.004308 |
| credit_g | california_housing | uniform | 3 | 0.427003 | 0.004929 |
| credit_g | kc1 | front_loaded | 3 | 86.49% | 0.24 pp |
| credit_g | kc1 | refinement_reserved | 3 | 86.10% | 0.27 pp |
| credit_g | kc1 | uniform | 3 | 85.78% | 0.00 pp |
| kc1 | california_housing | front_loaded | 3 | 0.415027 | 0.000887 |
| kc1 | california_housing | refinement_reserved | 3 | 0.429673 | 0.008884 |
| kc1 | california_housing | uniform | 3 | 0.438707 | 0.010226 |
| kc1 | credit_g | front_loaded | 3 | 79.33% | 0.29 pp |
| kc1 | credit_g | refinement_reserved | 3 | 79.50% | 0.50 pp |
| kc1 | credit_g | uniform | 3 | 78.67% | 0.76 pp |

This section uses only the 54 balanced, valid development evidence files referenced by the three frozen schedule artifacts. Historical failed/partial recovery attempts are retained in their original logs and cost records; they are not silently converted to successful scores or additional repetitions. Each task/seed/candidate appears once per fold. No mean or SD is computed by mixing different datasets or selection folds.

## Interpretation

On the original test splits, budget-aware has the lowest Housing RMSE, fixed allocation has the highest Credit G accuracy, and equal allocation has the highest KC1 accuracy. The KC1 equal-versus-AIDE accuracy difference is one example out of 422. KC1's majority accuracy is already 84.60%, and defect recall remains low. Report the full diagnostics alongside accuracy.

The original KC1 split has feature overlap across train/test, and the grouped track has prior program-development exposure to some newly assigned test rows. Both retain their existing limitations and are interpreted separately. The current statistics do not resolve uncertainty across independent agent runs.

## Reproduction and files

- [Individual run records](individual_runs.csv): seed, validation/test metrics, original tokens and iteration counts where available.
- [All metric summaries](metric_summaries.csv): means and explicit blank SDs for n=1; JSON stores unavailable SD as null.
- [All pairwise policy differences](policy_differences.csv): signed raw differences, display units, matched seeds, and paired-difference SD.
- [Individual development runs](development_runs.csv).
- [Development summaries](development_summaries.csv).
- [Full structured summary and source hashes](summary.json).

```sh
uv run python scripts/summarize_experiment_results.py --output reports/statistical_summary_reproduction
```

The script reads saved artifacts, verifies the frozen controls, and makes no API calls.
