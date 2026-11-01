# Independent original-split test evaluation

Descriptive run-level means, explicitly unavailable single-run standard deviations, development-seed variability, and all pairwise policy differences are available in the [statistical summary](../statistical_summary_v1/report.md).

The 12 existing pilot runs each contribute their previously validation-selected solution. Selection was checked from completed, nonbuggy journal nodes using only the saved validation metric and direction, with first-node tie breaking. All selected sources, journal/result hashes, split hashes, reference rules, and scoring code were fixed in evaluation_plan.json before any selected program was executed for this evaluation.

Each byte-identical selected program is locally refitted on the original training data with its original seed and hyperparameters. Its input directory contains only train.csv and validation.csv. A local evaluator supplies feature-only test queries to predict(X) and holds the test labels outside the model worker. There is no train-plus-validation refit, test-guided program selection, repair, hyperparameter change, or agent search. No LLM calls were made.

## Primary metrics

Housing values are RMSE in units of $100,000 (lower is better); classification values are label accuracy (higher is better). Validation scores below are independently recomputed during this replay, rather than extracted by an LLM.

| Dataset | Policy | Validation | Test | Test rows | Status |
| --- | --- | ---: | ---: | ---: | --- |
| california_housing | aide_capped | 0.426174 | 0.416369 | 4128 | completed |
| california_housing | equal_allocation | 0.441275 | 0.432552 | 4128 | completed |
| california_housing | fixed_schedule | 0.413181 | 0.404648 | 4128 | completed |
| california_housing | budget_aware | 0.409501 | 0.399548 | 4128 | completed |
| credit_g | aide_capped | 77.50% | 72.00% | 200 | completed |
| credit_g | equal_allocation | 78.00% | 72.00% | 200 | completed |
| credit_g | fixed_schedule | 79.50% | 73.50% | 200 | completed |
| credit_g | budget_aware | 80.00% | 72.00% | 200 | completed |
| kc1 | aide_capped | 86.73% | 86.26% | 422 | completed |
| kc1 | equal_allocation | 86.49% | 86.49% | 422 | completed |
| kc1 | fixed_schedule | 85.78% | 85.78% | 422 | completed |
| kc1 | budget_aware | 86.49% | 85.78% | 422 | completed |

## Observed comparisons

- Budget-aware prompting has the lowest observed Housing test RMSE (0.399548), followed by fixed allocation (0.404648), AIDE capped (0.416369), and equal allocation (0.432552).
- Fixed allocation has the highest observed Credit G test accuracy (73.50%, 147/200); the other three each score 72.00% (144/200). The validation leader therefore does not remain the sole leader on this test split.
- Equal allocation has the highest observed KC1 test accuracy (86.49%, 365/422), ahead of AIDE capped by one example (364/422). Fixed allocation and budget-aware prompting each score 362/422. This is a small, single-seed difference.
- Classification accuracy exceeds the training-majority references by modest amounts. Credit G positive recall ranges from 33.33% to 51.67%; KC1 defect recall ranges from 16.92% to 27.69%. Report these diagnostics alongside raw accuracy.

These are descriptive results. The differing validation/test rankings reinforce the need to distinguish validation selection from test evaluation and to avoid claims of a universally superior policy.

## Classification test diagnostics

Positive class is bad credit for Credit G and defective=True for KC1. F1 is on a 0–1 scale.

| Dataset | Policy/reference | Accuracy | Balanced accuracy | Positive precision | Positive recall | Positive F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| credit_g | aide_capped | 72.00% | 60.95% | 55.56% | 33.33% | 0.4167 |
| credit_g | equal_allocation | 72.00% | 64.76% | 53.85% | 46.67% | 0.5000 |
| credit_g | fixed_schedule | 73.50% | 67.26% | 56.36% | 51.67% | 0.5391 |
| credit_g | budget_aware | 72.00% | 63.81% | 54.17% | 43.33% | 0.4815 |
| kc1 | aide_capped | 86.26% | 61.68% | 62.96% | 26.15% | 0.3696 |
| kc1 | equal_allocation | 86.49% | 62.45% | 64.29% | 27.69% | 0.3871 |
| kc1 | fixed_schedule | 85.78% | 57.62% | 64.71% | 16.92% | 0.2683 |
| kc1 | budget_aware | 85.78% | 60.14% | 60.00% | 23.08% | 0.3333 |
| credit_g | training_majority_reference | 70.00% | 50.00% | 0.00% | 0.00% | 0.0000 |
| kc1 | training_majority_reference | 84.60% | 50.00% | 0.00% | 0.00% | 0.0000 |

## Training-only references

- california_housing: training_mean_reference; test rmse = 1.144806.
- credit_g: training_majority_reference; test accuracy = 0.700000.
- kc1: training_majority_reference; test accuracy = 0.845972.

## Interpretation and limitations

This completes local test scoring for the original single-seed agent pilot. These are original-split test scores for validation-selected programs, not repeated agent evaluations or evidence of statistical significance. The recorded generation token cost belongs to the original agent runs; the local fitting/scoring adds zero LLM tokens.

KC1's original test split has 213/422 rows with an exact training-feature match, so it measures the original row-split setting rather than generalization exclusively to new feature patterns. Compare the separately reported grouped sensitivity analysis without pooling cohorts or treating differences as causal effects. Original test labels were previously inspected for dataset quality, and the same source dataset was used in grouped sensitivity; the test was excluded from the original agents' workspaces but the project dataset is not wholly untouched by prior analysis.

Known code-audit caveats remain: budget-aware Housing fails on missing query coordinates, fixed-schedule Housing has an internal early-stopping/encoding concern, and three programs have dormant optional test-file branches. No such branch can read input/test.csv in these fitting workspaces because that file is absent. The selected programs are evaluated as originally generated, and future repairs require a separately named variant.

## Artifacts and reproduction

- [Pre-scoring plan](evaluation_plan.json)
- [Structured metrics](results.json)
- [Independent integrity and metric checks](integrity_checks.json)
- Frozen source copies, execution logs, predictions, and scored row IDs are under runs/original_test_evaluation_v1.

```sh
uv run python scripts/evaluate_original_test_splits.py \
  --run-root runs/original_test_evaluation_reproduction \
  --report-root reports/original_test_evaluation_reproduction
```

Use fresh output paths. No existing test result is replaced automatically; failed cells are retained with N/A metrics. All output comparisons must retain the same frozen selected source and original splits. LLM calls: 0.
