# three_state_feedback at 50,000 tokens: original-split test evaluation

Scored with the unchanged midterm_v1 evaluator functions and isolated worker: the validation-selected program is refitted on train only, receives feature-only test queries, and labels stay with the evaluator. No LLM calls. Single seed (42), n = 1 per cell: descriptive only, no ranking or significance claims.

## Main results at 50,000 tokens

Each cell reports the held-out test score and completed attempts out of attempts started. Every run had a ceiling of 10 attempts and used seed 42.

| Policy | California Housing RMSE ↓ | German Credit accuracy ↑ | KC1 accuracy ↑ |
| --- | ---: | ---: | ---: |
| Capped AIDE (B1) | 0.4164 · 7/8 | 72.00% · 6/7 | 86.26% · 7/8 |
| Original feedback heuristic (B5) | 0.4255 · 3/10 | 75.50% · 3/10 | 85.55% · 3/10 |
| Three-state feedback only | 0.4392 · 3/10 | 70.50% · 4/10 | 87.20% · 3/10 |
| Full gated allocator | 0.4015 · 6/10 | 74.50% · 7/10 | 85.55% · 6/10 |

Compared with capped AIDE, the full allocator reduced Housing RMSE by 0.0149 and increased German Credit accuracy by 2.50 percentage points. Its KC1 accuracy was 0.71 percentage points lower. It completed more attempts than B5 on all three datasets and more than capped AIDE on German Credit. The comparisons describe a single run per policy and dataset. [Capped AIDE held-out evaluation](../original_test_evaluation_v1/report.md) · [Attempt counts](../statistical_summary_v1/individual_runs.csv) · [B5 results](../feedback_heuristic_test_v1/report.md) · [Full allocator results](../gated_feedback_50k_test_v2/report.md)

## Additional baseline results at 50,000 tokens

| Policy | California Housing RMSE ↓ | Credit G accuracy ↑ | KC1 accuracy ↑ |
| --- | ---: | ---: | ---: |
| aide_capped | 0.4164 | 72.00% | 86.26% |
| equal_allocation | 0.4326 | 72.00% | 86.49% |
| fixed_schedule | 0.4046 | 73.50% | 85.78% |
| budget_aware | 0.3995 | 72.00% | 85.78% |
| feedback_heuristic (B5, amendment) | 0.4255 | 75.50% | 85.55% |
| **three_state_feedback** (50,000 tokens, amendment) | 0.4392 | 70.50% | 87.20% |

## three_state_feedback details

| Dataset | Run status | Attempts (completed/attempted) | Tokens / 50,000 | Validation | Test | Admission checks | Scoring |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| california_housing | iteration_limit | 3/10 | 48,908 | 0.4403 | 0.4392 | all passed | completed |
| credit_g | iteration_limit | 4/10 | 49,372 | 80.50% | 70.50% | all passed | completed |
| kc1 | iteration_limit | 3/10 | 50,000 | 86.26% | 87.20% | all passed | completed |

## Classification diagnostics (test)

| Dataset | Accuracy | Balanced accuracy | Positive precision | Positive recall | Positive F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| credit_g | 70.50% | 62.26% | 51.02% | 41.67% | 0.4587 |
| kc1 | 87.20% | 64.75% | 67.74% | 32.31% | 0.4375 |

KC1 caveats from midterm_v1 apply: the training-majority reference reaches 84.60% test accuracy, and about half of the original test rows share exact feature patterns with training.

