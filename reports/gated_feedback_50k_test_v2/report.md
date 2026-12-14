# gated_feedback at 50,000 tokens: original-split test evaluation

Scored with the unchanged midterm_v1 evaluator functions and isolated worker: the validation-selected program is refitted on train only, receives feature-only test queries, and labels stay with the evaluator. No LLM calls. Single seed (42), n = 1 per cell: descriptive only, no ranking or significance claims.

## Test results next to the 50,000-token midterm_v1 pilot and B5

| Policy | California Housing RMSE ↓ | Credit G accuracy ↑ | KC1 accuracy ↑ |
| --- | ---: | ---: | ---: |
| aide_capped | 0.4164 | 72.00% | 86.26% |
| equal_allocation | 0.4326 | 72.00% | 86.49% |
| fixed_schedule | 0.4046 | 73.50% | 85.78% |
| budget_aware | 0.3995 | 72.00% | 85.78% |
| feedback_heuristic (B5, amendment) | 0.4255 | 75.50% | 85.55% |
| **gated_feedback** (50,000 tokens, amendment) | 0.4015 | 74.50% | 85.55% |

## gated_feedback details

| Dataset | Run status | Attempts (completed/attempted) | Tokens / 50,000 | Validation | Test | Admission checks | Scoring |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| california_housing | iteration_limit | 6/10 | 49,811 | 0.4160 | 0.4015 | all passed | completed |
| credit_g | iteration_limit | 7/10 | 48,299 | 80.00% | 74.50% | all passed | completed |
| kc1 | iteration_limit | 6/10 | 50,000 | 86.49% | 85.55% | all passed | completed |

## Classification diagnostics (test)

| Dataset | Accuracy | Balanced accuracy | Positive precision | Positive recall | Positive F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| credit_g | 74.50% | 65.60% | 60.47% | 43.33% | 0.5049 |
| kc1 | 85.55% | 58.11% | 60.00% | 18.46% | 0.2824 |

KC1 caveats from midterm_v1 apply: the training-majority reference reaches 84.60% test accuracy, and about half of the original test rows share exact feature patterns with training.

