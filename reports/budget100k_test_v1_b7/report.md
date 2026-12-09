# B5, B6 and B7 at 100,000 tokens: original-split test evaluation

Amendment `protocols/amendment_budget100k_v1`: the only change from midterm_v1 is total_tokens = 100,000. Scored with the unchanged midterm_v1 scoring function (and, for SELA, the unchanged sela_v2 replay). No LLM calls. Seed 42, n = 1 per cell: descriptive only, no ranking or significance claims.

## Test results: same method at 50,000 and 100,000 tokens

| Method | Budget | California Housing RMSE ↓ | Credit G accuracy ↑ | KC1 accuracy ↑ |
| --- | ---: | ---: | ---: | ---: |
| B5 feedback heuristic | 50,000 | 0.4255 | 75.50% | 85.55% |
| B5 feedback heuristic | **100,000** | N/A | N/A | N/A |
| B6 ZEBRA | 50,000 | 0.4028 | 72.00% | 86.26% |
| B6 ZEBRA | **100,000** | N/A | N/A | N/A |
| B7 SELA | 50,000 | 0.4202 | 71.00% | 86.97% |
| B7 SELA | **100,000** | 0.4209 | 73.00% | 87.20% |

## Runs at 100,000 tokens

| Method | Dataset | Status | Tokens charged | Attempts completed/attempted | Drafts (B6) | SELA simulations | Admission | Scoring |
| --- | --- | --- | ---: | --- | :---: | :---: | --- | --- |
| B5 feedback heuristic | california_housing | — | — | — | — | — | FAILED: run_present | not scored: run missing or did not finish |
| B5 feedback heuristic | credit_g | — | — | — | — | — | FAILED: run_present | not scored: run missing or did not finish |
| B5 feedback heuristic | kc1 | — | — | — | — | — | FAILED: run_present | not scored: run missing or did not finish |
| B6 ZEBRA | california_housing | — | — | — | — | — | FAILED: run_present | not scored: run missing or did not finish |
| B6 ZEBRA | credit_g | — | — | — | — | — | FAILED: run_present | not scored: run missing or did not finish |
| B6 ZEBRA | kc1 | — | — | — | — | — | FAILED: run_present | not scored: run missing or did not finish |
| B7 SELA | california_housing | budget_exhausted | 91,169 | — | — | 1 | all passed | completed |
| B7 SELA | credit_g | budget_exhausted | 98,014 | — | — | 1 | all passed | completed |
| B7 SELA | kc1 | error | 85,389 | — | — | 2 | all passed | completed |

## Classification diagnostics (test, 100,000 tokens)

| Method | Dataset | Accuracy | Balanced accuracy | Positive precision | Positive recall | Positive F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B7 SELA | credit_g | 73.00% | 60.71% | 60.00% | 30.00% | 0.4000 |
| B7 SELA | kc1 | 87.20% | 62.87% | 72.00% | 27.69% | 0.4000 |

Limitations: n = 1 per cell; KC1 has train/test pattern overlap (majority reference 84.60%); B5 and B6 were designed after pilot results and this experiment after the 50,000-token results; B6 sets AIDE's number of drafts; SELA settings differ from its paper (see amendment_sela_v2). B1 at 100,000 tokens (Ghazal) is the reference point and is reported separately.

