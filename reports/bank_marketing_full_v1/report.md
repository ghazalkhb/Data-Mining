# Bank Marketing full comparison

The nine approaches share one stratified Bank Marketing split with 8,238 test cases, and use agent seeds 101 and 102 at each budget. The primary selection metric is validation accuracy. The test evaluator reports accuracy and balanced accuracy. The training-majority classifier reaches 88.74% test accuracy and 50.00% balanced accuracy.

B3 uses the previously selected front-loaded schedule at both budgets. B6 charges the ZEBRA controller call to its cap. B7 counts completed SELA simulations, while the other policies count completed AIDE attempts. SELA programs are replayed in the pinned SELA environment. When search stops early, the evaluator scores the best valid completed program when one exists and retains the stop status in the run-level results.

## 50,000-token budget

| Approach | Scored runs | Mean test accuracy | Mean balanced accuracy | Completed attempts or simulations (101 / 102) | Mean tokens charged |
| --- | ---: | ---: | ---: | ---: | ---: |
| aide_capped | 2/2 | 90.28% | 61.73% | 6 / 6 | 47,718 |
| equal_allocation | 2/2 | 90.34% | 62.22% | 3 / 2 | 49,513 |
| fixed_schedule | 2/2 | 90.36% | 62.41% | 5 / 5 | 48,864 |
| budget_aware | 2/2 | 90.26% | 62.15% | 6 / 6 | 48,454 |
| feedback_heuristic | 2/2 | 90.29% | 61.86% | 3 / 3 | 48,314 |
| zebra | 2/2 | 90.26% | 62.55% | 6 / 7 | 49,100 |
| sela | 2/2 | 90.34% | 62.26% | 1 / 1 | 47,687 |
| three_state_feedback | 2/2 | 90.26% | 61.75% | 2 / 3 | 48,640 |
| gated_feedback | 2/2 | 90.32% | 62.42% | 6 / 6 | 48,662 |

## 100,000-token budget

| Approach | Scored runs | Mean test accuracy | Mean balanced accuracy | Completed attempts or simulations (101 / 102) | Mean tokens charged |
| --- | ---: | ---: | ---: | ---: | ---: |
| aide_capped | 2/2 | 90.33% | 62.17% | 10 / 10 | 83,693 |
| equal_allocation | 2/2 | 90.30% | 62.24% | 10 / 10 | 86,170 |
| fixed_schedule | 2/2 | 90.34% | 62.15% | 10 / 10 | 75,888 |
| budget_aware | 2/2 | 90.22% | 62.81% | 10 / 10 | 76,892 |
| feedback_heuristic | 2/2 | 90.29% | 62.31% | 10 / 10 | 79,288 |
| zebra | 2/2 | 90.28% | 62.16% | 10 / 10 | 79,034 |
| sela | 2/2 | 90.21% | 61.34% | 2 / 2 | 86,892 |
| three_state_feedback | 2/2 | 90.37% | 62.89% | 10 / 10 | 83,460 |
| gated_feedback | 2/2 | 90.33% | 62.73% | 10 / 10 | 83,684 |

36 of 36 cells have recorded outcomes and 36 have held-out scores. Recorded usage totals 2,343,907 tokens. Means use the scored runs. The accompanying CSV retains each seed and any error status.

[Run-level results](results.csv) · [Evaluation plan](plan.json) · [Split details and seed-level 50k pilot](../bank_marketing_50k_v1/report.md)
