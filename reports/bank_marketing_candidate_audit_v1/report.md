# Bank Marketing candidate selection audit

We audited 241 completed records across 36 saved runs. We scored 229 candidates on the original validation split, including six SELA simulations with saved validation predictions. Eleven records had no valid score and one candidate returned invalid predictions. The median candidate disagreed with its run’s original choice on 1.00% of validation rows.

The alternative picks the candidate with highest validation balanced accuracy, retaining the original choice on ties. Selections were fixed before held-out replay. The primary comparison uses the four gated runs. Both candidates come from the same run, so model token usage is identical. The 32 original AIDE test scores reproduced exactly for accuracy and balanced accuracy. The same test split had been used in the earlier benchmark, so this is an exploratory analysis.

## Gated allocator averages across seeds 101 and 102

| Budget | Test accuracy, original → new | Balanced accuracy, original → new | Positive recall, original → new |
| --- | ---: | ---: | ---: |
| 50,000 | 90.32% → 90.33% (+0.01 pp) | 62.42% → 63.41% (+0.99 pp) | 26.40% → 28.66% (+2.26 pp) |
| 100,000 | 90.33% → 89.94% (-0.39 pp) | 62.73% → 63.88% (+1.15 pp) | 27.10% → 30.23% (+3.12 pp) |

The gate selected a different program in three of the four runs. All three improved held-out balanced accuracy and positive recall. Across the 32 AIDE runs, the selection changed in 22 runs. Of those 22, 21 improved balanced accuracy and one declined. The unweighted mean gain across all 32 runs was 1.01 percentage points.

As a secondary result, SELA changed its candidate in one of four runs. On 100k seed 102, held-out balanced accuracy rose from 61.45% to 75.11% and positive recall rose from 24.35% to 58.19%. Overall accuracy fell from 90.19% to 88.21%. The validation replay matched the archived predictions. The other three SELA runs selected the same program.

[Candidate validation audit](validation_candidates.csv) · [AIDE held-out comparisons](holdout_comparison.csv) · [Frozen AIDE choices](holdout_selection_plan.json) · [SELA replay](sela_reselected/100000/seed102/bank_marketing/result.json)
