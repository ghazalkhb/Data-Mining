# ZEBRA (adapted to AIDE): original-split test evaluation

Scored with the unchanged midterm_v1 evaluator functions and isolated worker. No LLM calls. Single seed (42), n = 1 per cell: descriptive only, no ranking or significance claims.

## Test results next to earlier policies

| Policy | California Housing RMSE ↓ | Credit G accuracy ↑ | KC1 accuracy ↑ |
| --- | ---: | ---: | ---: |
| aide_capped | 0.4164 | 72.00% | 86.26% |
| equal_allocation | 0.4326 | 72.00% | 86.49% |
| fixed_schedule | 0.4046 | 73.50% | 85.78% |
| budget_aware | 0.3995 | 72.00% | 85.78% |
| feedback_heuristic | 0.4255 | 75.50% | 85.55% |
| **zebra** (amendment) | 0.4028 | 72.00% | 86.26% |

## ZEBRA decisions and costs

| Dataset | Explore / refine tokens | Drafts | Fallback | Controller tokens | Agent tokens | Attempts (completed/attempted) | Admission | Scoring |
| --- | --- | :---: | :---: | ---: | ---: | --- | --- | --- |
| california_housing | 25,456 / 23,837 | 4 | False | 707 | 44690 | 6/10 | all passed | completed |
| credit_g | 29,544 / 19,754 | 5 | False | 702 | 46235 | 7/10 | all passed | completed |
| kc1 | 30,538 / 18,759 | 5 | False | 703 | 47263 | 7/10 | all passed | completed |

## Classification diagnostics (test)

| Dataset | Accuracy | Balanced accuracy | Positive precision | Positive recall | Positive F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| credit_g | 72.00% | 63.81% | 54.17% | 43.33% | 0.4815 |
| kc1 | 86.26% | 57.27% | 76.92% | 15.38% | 0.2564 |

ZEBRA differs from the other policies in one AIDE setting (number of drafts), as documented in protocols/amendment_zebra_v1. KC1 caveats from midterm_v1 apply (majority reference 84.60%).

