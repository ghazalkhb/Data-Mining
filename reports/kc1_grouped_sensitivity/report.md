# KC1 grouped-split sensitivity analysis

For individual run records, single-run mean/SD handling, KC1 reference comparisons, and policy differences kept separate from the original experiment, see the [statistical summary](../statistical_summary_v1/report.md).

This is a local retraining experiment using the four frozen programs previously selected by the agents. There is no new agent search, schedule tuning, hyperparameter selection, or LLM spending. The policy names identify each program's origin; the allocation policies are not executed in this analysis.

## Protocol

Exact equality of all 21 predictor values defines a group; labels are excluded from group identity. All rows are retained, including conflicting-label groups. A single StratifiedGroupKFold partition with five folds, shuffle=True and random_state=42 was specified before fitting: fold 0 is test, fold 1 is validation, and folds 2–4 are training. No alternative partition was tried or selected using model scores.

| Split | Rows | Feature groups | Positive rows | Positive fraction |
| --- | ---: | ---: | ---: | ---: |
| train | 1264 | 715 | 195 | 15.43% |
| validation | 423 | 239 | 66 | 15.60% |
| test | 422 | 238 | 65 | 15.40% |

All source rows occur once, every pair of splits has zero shared feature groups, and all 20 conflicting-label groups are retained within single splits. Groups range up to 112 rows, so realized split sizes and class fractions are approximate. The protocol, row IDs, group IDs, source/code checksums, and data-file checksums were saved before training.

The original saved source files were copied byte-for-byte and retain their original preprocessing, hyperparameters, and random_state=42. Each program executes with only grouped train.csv and validation.csv in its input directory. The evaluator supplies feature-only test queries to predict(X); labeled test data are not available to the solution during fitting. No refit on train plus validation is performed.

## Grouped test results

Rows represent frozen selected programs, rather than newly searched agent baselines. Positive means defective. Group-weighted accuracy gives each distinct feature pattern equal total weight.

| Program origin | Accuracy | Balanced accuracy | Positive precision | Positive recall | Positive F1 | Group-weighted accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| aide_capped | 85.07% | 62.23% | 52.78% | 29.23% | 0.3762 | 75.79% |
| equal_allocation | 85.78% | 60.77% | 59.26% | 24.62% | 0.3478 | 77.05% |
| fixed_schedule | 85.07% | 54.68% | 58.33% | 10.77% | 0.1818 | 75.37% |
| budget_aware | 86.02% | 60.91% | 61.54% | 24.62% | 0.3516 | 77.47% |
| train_majority_reference | 84.60% | 50.00% | 0.00% | 0.00% | 0.0000 | 74.53% |

## Observations

The budget-aware-origin program has the highest grouped test accuracy (86.02%), ahead of the equal-allocation-origin program by 1 correct test prediction. This single-partition difference does not establish a policy advantage.

The AIDE-origin program has the highest positive recall (29.23%), balanced accuracy (62.23%), and positive F1 (0.3762). The accuracy ranking therefore does not identify the best defect detector on every metric.

The majority reference already achieves 84.60% accuracy; the best raw accuracy improves on it by 1.42 percentage points. All four programs miss most defective examples. Group-weighted accuracy is lower than row accuracy, showing that weighting repeated patterns changes the performance summary.

## Original versus grouped validation

These columns concern different cohorts and class distributions. Differences are descriptive sensitivity findings, not paired estimates of the causal effect of grouping. The grouped validation scores were not used to select programs or tune them.

| Program origin | Original validation accuracy | Grouped validation accuracy | Grouped validation balanced accuracy |
| --- | ---: | ---: | ---: |
| aide_capped | 86.73% | 86.05% | 63.33% |
| equal_allocation | 86.49% | 85.11% | 61.54% |
| fixed_schedule | 85.78% | 85.34% | 56.74% |
| budget_aware | 86.49% | 86.52% | 60.52% |

## Interpretation and limitations

The grouped split removes exact feature-pattern overlap between fitting and scoring data. Inspect the majority reference, class-sensitive metrics, and group-weighted scores alongside raw accuracy; different class proportions and repeated patterns can change their interpretation.

This remains one grouped partition and one model seed. There are no repeated agent runs, confidence claims, or tests of statistical significance. The programs were originally selected using the original KC1 training/validation data; rows from those original roles can enter this new grouped test partition. Consequently, the new test is withheld from these retraining runs but is not an entirely fresh dataset independent of earlier program development. The original-to-grouped role cross-tab is recorded in protocol.json. This analysis supports robustness discussion and cannot establish a new ranking of allocation policies.

Conflicting-label groups are retained rather than arbitrarily relabeled. Grouping handles overlap, not label ambiguity, unmeasured predictors, near duplicates, or the absence of reliable software-module identifiers. A full revised agent experiment would need to freeze this new protocol before search and reconsider relevant schedule-development evidence.

## Files and reproduction

- Prepared grouped splits: `prepared_data/kc1_grouped_sensitivity`.
- Frozen source copies, execution logs, prediction arrays, and labeled evaluator outputs: `runs/kc1_grouped_sensitivity`.
- [Protocol fixed before fitting](protocol.json).
- [Structured results](results.json).

Run from the project root; use fresh output paths to repeat:

```sh
uv run python scripts/run_kc1_grouped_sensitivity.py \
  --data-root prepared_data/kc1_grouped_sensitivity_reproduction \
  --run-root runs/kc1_grouped_sensitivity_reproduction \
  --report-root reports/kc1_grouped_sensitivity_reproduction
```

LLM calls: 0. New LLM tokens: 0. The sensitivity calculation incurs local CPU time only.
