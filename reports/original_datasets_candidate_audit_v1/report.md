# Candidate selection on the original datasets

This offline comparison uses the same candidate programs from each agent run. German Credit and KC1 select by validation balanced accuracy. California Housing selects by mean RMSE over four target-price bands. Band boundaries are training quartiles 1.198, 1.798, 2.6462 in units of $100,000. Each band contributes equally. We also report standard pooled RMSE. The held-out set was opened after selection. All original test splits had been used in earlier reporting, so these are exploratory results.

The audit considered 194 completed journal entries and scored 190 on validation. The original selected program replayed on validation in 27 of the 27 runs with candidate logs. All use agent seed 42. At 50k, the available policies are capped AIDE, equal allocation, fixed schedule, budget-aware prompting, and three-state feedback. At 100k, the first four are available. The original B5, ZEBRA, SELA and full gated runs lack local candidate-level logs, so their historical scores are outside the paired comparison.

## Mean held-out results by dataset and budget

| Dataset and budget | Comparable runs | Selections changed | Task metric, old → new | Standard metric, old → new | Positive recall, old → new |
| --- | ---: | ---: | ---: | ---: | ---: |
| California Housing · 50,000 | 5/5 | 0 | 0.3907 → 0.3907 | 0.4185 → 0.4185 | — |
| German Credit · 50,000 | 5/5 | 0 | 63.81% → 63.81% | 72.00% → 72.00% | 43.33% → 43.33% |
| KC1 · 50,000 | 5/5 | 2 | 61.33% → 64.01% | 86.30% → 86.16% | 25.23% → 32.00% |
| California Housing · 100,000 | 4/4 | 0 | 0.3716 → 0.3716 | 0.4007 → 0.4007 | — |
| German Credit · 100,000 | 4/4 | 0 | 64.38% → 64.38% | 72.62% → 72.62% | 43.75% → 43.75% |
| KC1 · 100,000 | 4/4 | 4 | 62.17% → 63.13% | 86.55% → 86.85% | 26.92% → 28.85% |

## Individual held-out comparisons

| Dataset and budget | Policy | Changed selection | Task metric, old → new | Standard metric, old → new |
| --- | --- | --- | ---: | ---: |
| California Housing · 50,000 | aide_capped | No | 0.3866 → 0.3866 | 0.4164 → 0.4164 |
| California Housing · 50,000 | budget_aware | No | 0.3750 → 0.3750 | 0.3995 → 0.3995 |
| California Housing · 50,000 | equal_allocation | No | 0.4058 → 0.4058 | 0.4326 → 0.4326 |
| California Housing · 50,000 | fixed_schedule | No | 0.3790 → 0.3790 | 0.4046 → 0.4046 |
| German Credit · 50,000 | aide_capped | No | 60.95% → 60.95% | 72.00% → 72.00% |
| German Credit · 50,000 | budget_aware | No | 63.81% → 63.81% | 72.00% → 72.00% |
| German Credit · 50,000 | equal_allocation | No | 64.76% → 64.76% | 72.00% → 72.00% |
| German Credit · 50,000 | fixed_schedule | No | 67.26% → 67.26% | 73.50% → 73.50% |
| KC1 · 50,000 | aide_capped | No | 61.68% → 61.68% | 86.26% → 86.26% |
| KC1 · 50,000 | budget_aware | No | 60.14% → 60.14% | 85.78% → 85.78% |
| KC1 · 50,000 | equal_allocation | Yes | 62.45% → 68.11% | 86.49% → 86.49% |
| KC1 · 50,000 | fixed_schedule | Yes | 57.62% → 65.38% | 85.78% → 85.07% |
| California Housing · 100,000 | aide_capped | No | 0.3681 → 0.3681 | 0.3961 → 0.3961 |
| California Housing · 100,000 | budget_aware | No | 0.3802 → 0.3802 | 0.4107 → 0.4107 |
| California Housing · 100,000 | equal_allocation | No | 0.3689 → 0.3689 | 0.4011 → 0.4011 |
| California Housing · 100,000 | fixed_schedule | No | 0.3690 → 0.3690 | 0.3950 → 0.3950 |
| German Credit · 100,000 | aide_capped | No | 63.81% → 63.81% | 72.00% → 72.00% |
| German Credit · 100,000 | budget_aware | No | 65.12% → 65.12% | 72.50% → 72.50% |
| German Credit · 100,000 | equal_allocation | No | 62.50% → 62.50% | 71.50% → 71.50% |
| German Credit · 100,000 | fixed_schedule | No | 66.07% → 66.07% | 74.50% → 74.50% |
| KC1 · 100,000 | aide_capped | Yes | 62.45% → 60.14% | 86.49% → 85.78% |
| KC1 · 100,000 | budget_aware | Yes | 60.42% → 64.61% | 86.26% → 86.97% |
| KC1 · 100,000 | equal_allocation | Yes | 62.45% → 64.75% | 86.49% → 87.20% |
| KC1 · 100,000 | fixed_schedule | Yes | 63.35% → 63.01% | 86.97% → 87.44% |
| California Housing · 50,000 | three_state_feedback | No | 0.4074 → 0.4074 | 0.4392 → 0.4392 |
| German Credit · 50,000 | three_state_feedback | No | 62.26% → 62.26% | 70.50% → 70.50% |
| KC1 · 50,000 | three_state_feedback | No | 64.75% → 64.75% | 87.20% → 87.20% |

[Validation audit](validation_candidates.csv) · [Frozen choices](frozen_validation_choices.json) · [Held-out comparisons](holdout_comparison.csv) · [Protocol](audit_protocol.json)
