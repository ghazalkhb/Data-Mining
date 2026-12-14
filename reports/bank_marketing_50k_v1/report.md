# Bank Marketing at 50,000 tokens

The experiment uses UCI’s `bank-additional-full.csv` and excludes call duration for a pre-call prediction task. The stratified split uses seed 42. The agent runs use seeds 101 and 102. The agent selects a program by completed validation accuracy. The held-out evaluator receives the selected program and feature-only test queries.

The split has 24,712 training, 8,238 validation, and 8,238 test rows. Test prevalence is 11.26%. The training-majority classifier reaches 88.74% test accuracy and 50.00% balanced accuracy.

Exact feature patterns from training or validation recur in 636 test rows after excluding duration. The last two columns show a post hoc sensitivity check on the 7,602 remaining rows using the same predictions.

| Policy | Seed | Status | Tokens | Completed / started | Test accuracy | Balanced accuracy | Accuracy on unseen patterns | Balanced accuracy on unseen patterns |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| aide_capped | 101 | completed | 45,437 | 6/7 | 90.26% | 61.45% | 90.24% | 62.22% |
| aide_capped | 102 | completed | 50,000 | 6/7 | 90.29% | 62.02% | 90.24% | 62.72% |
| feedback_heuristic | 101 | completed | 48,962 | 3/10 | 90.26% | 61.77% | 90.21% | 62.35% |
| feedback_heuristic | 102 | completed | 47,667 | 3/10 | 90.31% | 61.94% | 90.27% | 62.63% |
| three_state_feedback | 101 | completed | 48,635 | 2/10 | 90.23% | 61.47% | 90.17% | 62.13% |
| three_state_feedback | 102 | completed | 48,644 | 3/10 | 90.29% | 62.02% | 90.24% | 62.72% |
| gated_feedback | 101 | completed | 47,323 | 6/10 | 90.25% | 62.38% | 90.19% | 62.94% |
| gated_feedback | 102 | completed | 50,000 | 6/10 | 90.39% | 62.45% | 90.34% | 63.18% |

The table contains 8 of eight planned runs and accounts for 386,668 tokens. Comparisons are descriptive with two agent seeds on one fixed data split.

[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
