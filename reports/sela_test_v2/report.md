# SELA under the shared token budget: original-split test evaluation

SELA (official MetaGPT implementation, pinned) under the same 50,000-token cap, model, splits and seed. Its selected code is replayed once on the hidden test features and scored with the unchanged midterm_v1 function. No LLM calls in scoring. n = 1 per cell: descriptive only.

## Test results next to earlier policies

| Policy | California Housing RMSE ↓ | Credit G accuracy ↑ | KC1 accuracy ↑ |
| --- | ---: | ---: | ---: |
| aide_capped | 0.4164 | 72.00% | 86.26% |
| equal_allocation | 0.4326 | 72.00% | 86.49% |
| fixed_schedule | 0.4046 | 73.50% | 85.78% |
| budget_aware | 0.3995 | 72.00% | 85.78% |
| feedback_heuristic | 0.4255 | 75.50% | 85.55% |
| zebra | 0.4028 | 72.00% | 86.26% |
| **sela** (amendment) | 0.4202 | 71.00% | 86.97% |

## SELA runs

| Dataset | Status | Finished simulations | Selected node | API calls | Tokens / 50,000 | Validation (search) | Validation (replay) | Dev replay matches | Replay errors | Admission | Scoring |
| --- | --- | :---: | --- | ---: | ---: | ---: | ---: | :---: | :---: | --- | --- |
| california_housing | budget_exhausted | 1 | 0 | 15 | 48,787 | 0.4286 | 0.4286 | False | 0 | all passed | completed |
| credit_g | budget_exhausted | 1 | 0 | 15 | 47,900 | 75.50% | 75.50% | True | 0 | all passed | completed |
| kc1 | budget_exhausted | 1 | 0 | 15 | 44,622 | 86.26% | 86.26% | True | 0 | all passed | completed |

Deviations from the SELA paper, all predeclared in protocols/amendment_sela_v2: Claude Sonnet 5.5 instead of DeepSeek-V2.5; a 50,000-token cap; the test split hidden from the agent; numpy, pandas, scipy and scikit-learn only; accuracy/RMSE as the selection metric. KC1 caveats from midterm_v1 apply (majority reference 84.60%).

