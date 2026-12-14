# Feedback heuristic: original-split test evaluation

Scored with the unchanged midterm_v1 evaluator functions and isolated worker: the validation-selected program is refitted on train only, receives feature-only test queries, and labels stay with the evaluator. No LLM calls. Single seed (42), n = 1 per cell: descriptive only, no ranking or significance claims.

## Test results next to the midterm_v1 pilot

| Policy | California Housing RMSE ↓ | Credit G accuracy ↑ | KC1 accuracy ↑ |
| --- | ---: | ---: | ---: |
| aide_capped | 0.4164 | 72.00% | 86.26% |
| equal_allocation | 0.4326 | 72.00% | 86.49% |
| fixed_schedule | 0.4046 | 73.50% | 85.78% |
| budget_aware | 0.3995 | 72.00% | 85.78% |
| **feedback_heuristic** (amendment) | 0.4255 | 75.50% | 85.55% |

## Feedback heuristic details

| Dataset | Run status | Attempts (completed/attempted) | Tokens / 50,000 | Validation | Test | Admission checks | Scoring |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| california_housing | iteration_limit | 3/10 | 48,253 | 0.4280 | 0.4255 | all passed | completed |
| credit_g | iteration_limit | 3/10 | 48,314 | 78.50% | 75.50% | all passed | completed |
| kc1 | iteration_limit | 3/10 | 47,933 | 86.26% | 85.55% | all passed | completed |

## Classification diagnostics (test)

| Dataset | Accuracy | Balanced accuracy | Positive precision | Positive recall | Positive F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| credit_g | 75.50% | 65.83% | 64.10% | 41.67% | 0.5051 |
| kc1 | 85.55% | 58.11% | 60.00% | 18.46% | 0.2824 |

KC1 caveats from midterm_v1 apply: the training-majority reference reaches 84.60% test accuracy, and about half of the original test rows share exact feature patterns with training.

