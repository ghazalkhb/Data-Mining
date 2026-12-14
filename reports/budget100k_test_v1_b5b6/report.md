# B5, B6 and B7 at 100,000 tokens: original-split test evaluation

Amendment `protocols/amendment_budget100k_v1`: the only change from midterm_v1 is total_tokens = 100,000. Scored with the unchanged midterm_v1 scoring function (and, for SELA, the unchanged sela_v2 replay). No LLM calls. Seed 42, n = 1 per cell: descriptive only, no ranking or significance claims.

## Test results: same method at 50,000 and 100,000 tokens

| Method | Budget | California Housing RMSE ↓ | Credit G accuracy ↑ | KC1 accuracy ↑ |
| --- | ---: | ---: | ---: | ---: |
| B5 feedback heuristic | 50,000 | 0.4255 | 75.50% | 85.55% |
| B5 feedback heuristic | **100,000** | 0.4119 | 73.00% | 86.49% |
| B6 ZEBRA | 50,000 | 0.4028 | 72.00% | 86.26% |
| B6 ZEBRA | **100,000** | 0.3956 | 73.00% | 86.73% |
| B7 SELA | 50,000 | 0.4202 | 71.00% | 86.97% |
| B7 SELA | **100,000** | N/A | N/A | N/A |

## Runs at 100,000 tokens

| Method | Dataset | Status | Tokens charged | Attempts completed/attempted | Drafts (B6) | SELA simulations | Admission | Scoring |
| --- | --- | --- | ---: | --- | :---: | :---: | --- | --- |
| B5 feedback heuristic | california_housing | iteration_limit | 79,857 | 10/10 | — | — | all passed | completed |
| B5 feedback heuristic | credit_g | iteration_limit | 73,522 | 10/10 | — | — | all passed | completed |
| B5 feedback heuristic | kc1 | iteration_limit | 75,416 | 10/10 | — | — | all passed | completed |
| B6 ZEBRA | california_housing | iteration_limit | 91,737 | 10/10 | 8 | — | all passed | completed |
| B6 ZEBRA | credit_g | iteration_limit | 77,265 | 10/10 | 9 | — | all passed | completed |
| B6 ZEBRA | kc1 | iteration_limit | 77,303 | 10/10 | 9 | — | all passed | completed |
| B7 SELA | california_housing | — | — | — | — | — | FAILED: artifacts_readable | not scored: FileNotFoundError: [Errno 2] No such file or directory: '/Users/sarafehresti/Documents/GitHub/Data-Mining/runs/budget100k_v1_run2/evaluation/california_housing/sela/seed42/tokens.jsonl' |
| B7 SELA | credit_g | — | — | — | — | — | FAILED: artifacts_readable | not scored: FileNotFoundError: [Errno 2] No such file or directory: '/Users/sarafehresti/Documents/GitHub/Data-Mining/runs/budget100k_v1_run2/evaluation/credit_g/sela/seed42/tokens.jsonl' |
| B7 SELA | kc1 | — | — | — | — | — | FAILED: artifacts_readable | not scored: FileNotFoundError: [Errno 2] No such file or directory: '/Users/sarafehresti/Documents/GitHub/Data-Mining/runs/budget100k_v1_run2/evaluation/kc1/sela/seed42/tokens.jsonl' |

## Classification diagnostics (test, 100,000 tokens)

| Method | Dataset | Accuracy | Balanced accuracy | Positive precision | Positive recall | Positive F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B5 feedback heuristic | credit_g | 73.00% | 63.57% | 57.14% | 40.00% | 0.4706 |
| B5 feedback heuristic | kc1 | 86.49% | 62.45% | 64.29% | 27.69% | 0.3871 |
| B6 ZEBRA | credit_g | 73.00% | 64.05% | 56.82% | 41.67% | 0.4808 |
| B6 ZEBRA | kc1 | 86.73% | 59.44% | 76.47% | 20.00% | 0.3171 |

Limitations: n = 1 per cell; KC1 has train/test pattern overlap (majority reference 84.60%); B5 and B6 were designed after pilot results and this experiment after the 50,000-token results; B6 sets AIDE's number of drafts; SELA settings differ from its paper (see amendment_sela_v2). B1 at 100,000 tokens (Ghazal) is the reference point and is reported separately.

