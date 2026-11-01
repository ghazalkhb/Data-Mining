# Audit of the 12 selected baseline programs

Subsequent work: [independent original-split test scoring](../original_test_evaluation_v1/report.md) is now complete for all 12 programs. The audit below records the preceding source review and validation-only probes; its known program caveats remain applicable.

## Verdict

All 12 selected programs reproduce their saved validation metrics within the precision originally printed. Source review found no direct use of the validation target as a feature, no fitting of the final model or its preprocessing on the external validation set, and no incorrect primary metric formula.

One confirmed task-compliance failure remains: the budget-aware California Housing program cannot predict when query coordinates contain missing values. There is also an internal early-stopping validation concern in the fixed-schedule Housing program, plus three dormant test-file branches that should be disclosed and excluded from future search execution environments.

These findings support the correctness of the existing validation numbers on the current inputs. They do not establish independent test performance, repeated-run reliability, or validity of every earlier program in each search trajectory.

## Scope and method

- Reviewed all 12 frozen `evaluation/*/*/seed42/best_solution.py` programs against the task text in `baselines/common/data.py`.
- Confirmed each selected source exactly matches a saved journal node. Each saved workspace's train/validation CSV bytes match the prepared data, and none contains `input/test.csv`.
- Replayed each program twice in fresh temporary workspaces: once with the original train/validation inputs and once with deterministically permuted validation labels. Training data were unchanged. Predictions from the second fitted program were scored against the original validation labels.
- Independently computed RMSE or accuracy from `predict(X)` using feature-only validation inputs. Compared scores using the original output's decimal precision, rather than requiring rounded saved numbers to equal full precision floats.
- Checked prediction shape and label/value validity, target-column insensitivity, row permutation with preserved indices, single-row prediction, missing inputs, and unseen categorical levels where applicable.
- Runtime CSV-read hooks allowed only the temporary train/validation inputs, and a Python socket hook blocked network connections. All recorded solution CSV reads were train and validation; no prohibited read or network attempt was recorded. This was a controlled replay, not an OS sandbox or a reconstruction of all historical filesystem accesses.
- Used fixed local seeds and one thread for BLAS/OpenMP. No LLM calls were made. No held-out test CSV was read. Original code, inputs, saved scores, and search artifacts were preserved.

Raw evidence is in [audit.json](audit.json), with per-program `checks.json`, captured standard output, and validation prediction arrays under each dataset/policy directory. The reusable runner is [scripts/audit_selected_solutions.py](../../scripts/audit_selected_solutions.py).

## Per-program findings

“No observed leakage” refers to the external validation target and fitting split, within this selected-program audit. Missing-value probes set all feature values in one query row to missing; unseen-category probes replace the categorical values in one query row with new levels. These are finite probes, not exhaustive input-space guarantees.

| Dataset | Policy | Independently recomputed validation metric | Target separation / train-only fitting | Metric and prediction interface | Missing values | Task or methodology notes |
| --- | --- | ---: | --- | --- | --- | --- |
| California Housing | AIDE capped | 0.426174268993 RMSE | No observed leakage | Pass | Pass | Geographic constants noted below |
| California Housing | Budget aware | 0.409501439597 RMSE | No observed leakage | Pass | **Fail** | Missing coordinates reach nearest neighbors before imputation |
| California Housing | Equal allocation | 0.441275445179 RMSE | No observed leakage | Pass | Pass | Dormant optional test-file branch |
| California Housing | Fixed schedule | 0.413180841651 RMSE | No observed external validation leakage | Pass | Pass | Supervised features are not nested inside internal early-stopping split |
| Credit G | AIDE capped | 0.775 accuracy | No observed leakage | Pass | Pass | Training-only CV with preprocessing inside pipeline |
| Credit G | Budget aware | 0.800 accuracy | No observed leakage | Pass | Pass | Unseen-category probe passed |
| Credit G | Equal allocation | 0.780 accuracy | No observed leakage | Pass | Pass | Unseen-category probe passed |
| Credit G | Fixed schedule | 0.795 accuracy | No observed leakage | Pass | Pass | Dormant optional test-file branch; unseen-category probe passed |
| KC1 | AIDE capped | 0.867298578199 accuracy | No observed leakage | Pass | Pass | Numeric-to-boolean labels match the parsed data |
| KC1 | Budget aware | 0.864928909953 accuracy | No observed leakage | Pass | Pass | Numeric-to-boolean labels match the parsed data |
| KC1 | Equal allocation | 0.864928909953 accuracy | No observed leakage | Pass | Pass | Dormant optional test-file branch |
| KC1 | Fixed schedule | 0.857819905213 accuracy | No observed leakage | Pass | Pass | Imputer and scaler fitted on training inputs |

All 12 programs passed target-column insensitivity, row-order/index consistency, single-row prediction, and output-shape checks in both replays. Predictions remained unchanged after complete retraining with permuted validation labels in all 12 cases. All four Credit G programs passed the unseen-category probe; the numeric-only datasets have no categorical-input probe.

## Confirmed failure: missing coordinates in budget-aware Housing

Source: [budget-aware Housing program](../../runs/all_baselines_anthropic_50k_v2/evaluation/california_housing/budget_aware/seed42/best_solution.py).

- Lines 47–48 return raw latitude/longitude values.
- Lines 51–53 fit/query `NearestNeighbors` on those coordinates.
- Lines 93–96 compute neighbor features before the final imputer transforms the assembled features.
- A missing query coordinate therefore raises `ValueError: Input X contains NaN` in the neighbor step. Both original and permuted-label replays fail the missing-input probe in the same way.
- The task explicitly requires handling missing values. This is a confirmed robustness violation, not evidence of label leakage or a false reported score.
- The current prepared Housing training and validation inputs contain no missing values, so the failure does not invalidate the reproduced RMSE on those inputs.

Recommended correction for a separately identified repaired version: fit a coordinate imputer on training features and apply it consistently before both reference-neighbor fitting and query-neighbor lookup, preserving out-of-fold label encoding. Retest missing coordinates and preserve the original selected artifact and its score. No repair was substituted into the submitted results by this audit.

## Methodology concern: fixed-schedule Housing early stopping

Source: [fixed-schedule Housing program](../../runs/all_baselines_anthropic_50k_v2/evaluation/california_housing/fixed_schedule/seed42/best_solution.py).

- Lines 90–97 generate out-of-fold neighbor target summaries from training labels. A row's own target is excluded from the reference fold used for its feature vector. This is legitimate supervised feature engineering for the external validation experiment.
- Lines 110–126 assemble all training features first and then fit `HistGradientBoostingRegressor` with `early_stopping=True` and `validation_fraction=0.1`.
- The estimator's internal validation partition is created after the supervised encodings are computed. Labels later assigned to that internal holdout can already contribute to other rows' neighbor summaries. The encoding folds do not guarantee isolation of that internal early-stopping holdout.
- The external `validation.csv` targets are still used only for the outer RMSE calculation at lines 137–139; the reproduced external score remains a valid observed validation score. The concern is the cleanliness of the internal early-stopping signal, not confirmed fitting on the external validation set.

For a future repaired experiment, either disable internal early stopping and precommit the iteration count, or implement an explicit internal split whose supervised encodings use only its fitting portion. Do not silently alter this archived selected solution.

## Conditional test-file branches

These three sources contain optional test prediction code:

| Source | Lines | Executed replay behavior |
| --- | --- | --- |
| [Housing / equal allocation](../../runs/all_baselines_anthropic_50k_v2/evaluation/california_housing/equal_allocation/seed42/best_solution.py) | 67–74 | Checks for `./input/test.csv`; file absent; no test read |
| [Credit G / fixed schedule](../../runs/all_baselines_anthropic_50k_v2/evaluation/credit_g/fixed_schedule/seed42/best_solution.py) | 66–72 | Checks for `./input/test.csv`; file absent; no test read |
| [KC1 / equal allocation](../../runs/all_baselines_anthropic_50k_v2/evaluation/kc1/equal_allocation/seed42/best_solution.py) | 51–57 | Checks for `./input/test.csv`; file absent; no test read |

The original workspaces also lack that file. Source review shows these branches only predict and write output, rather than fit on test data. There is no observed executed test-data violation. Nevertheless, they conflict with a strict source-level reading of “do not use test data” and would activate if that file were later introduced. Keep search/replay workspaces limited to training and validation. A future held-out scorer should call the frozen `predict(X)` with evaluator-supplied feature inputs and should not expose a labeled test file to top-level solution execution.

## Source evidence for each solution

Line numbers refer to the preserved selected files. The `source` field and SHA-256 in `audit.json` identify the exact reviewed program.

| Dataset / policy | Target exclusion and training fit | Primary metric | Notes |
| --- | --- | --- | --- |
| Housing / AIDE capped | 39, 59–66; fits at 78, 89, 98 | 120–122: square root of mean squared error | Train-fitted imputer; fixed-weight ensemble |
| Housing / budget aware | 17–21; OOF at 69–74; fit at 79, 90 | 105–107: square root of mean squared error | Neighbor summaries use training targets only |
| Housing / equal allocation | 10, 20, 25–29; fit at 52 | 63–65: square root of mean squared error | Training medians; default internal early stopping uses training data |
| Housing / fixed schedule | 16–25; imputer at 39; OOF at 90–97; fit at 126 | 137–139: square root of mean squared residuals | Internal early-stopping concern above |
| Credit G / AIDE capped | 15–16; pipeline at 39–77; train CV at 81–91 | 100–101: accuracy | Encoders/imputers are refitted within each training CV fold |
| Credit G / budget aware | 14–17; pipeline at 29–63 | 76–78: accuracy | Train-fitted imputation, log transform, scaling, one-hot encoding |
| Credit G / equal allocation | 14–18; pipeline at 20–51 | 61–63: accuracy | Train-fitted imputation/scaling/one-hot encoding |
| Credit G / fixed schedule | 15–19; pipeline at 21–52 | 63–64: accuracy | Same fitting separation; optional test branch above |
| KC1 / AIDE capped | 11, 17; imputer at 39; fit at 54 | 66–68: accuracy | Training targets converted to integers; predicted booleans agree with true labels |
| KC1 / budget aware | 11, 16; pipeline at 24–39 | 47–48: accuracy | Deterministic log feature transform; training-only imputation |
| KC1 / equal allocation | 14, 18; imputer at 27; fit at 38 | 47–49: accuracy | String-to-boolean label mapping is correct on the actual parsed data |
| KC1 / fixed schedule | 14, 22; imputer at 45; scaler at 48; fit at 52 | 65–67: accuracy | Training-only medians/scaling; deterministic engineered ratios |

All supported randomized model/CV constructors in the selected sources set seed 42. The imports use the allowed NumPy, pandas, scikit-learn, and standard-library packages. Housing sources embed city coordinates as feature-engineering constants; they do not fetch geographic data. Disclose this model-supplied domain knowledge if “no other data” is interpreted to exclude external geographic constants.

## What this audit resolves and leaves open

Resolved: the saved selected programs, model input separation, primary metric calculations, prediction interfaces on the tested inputs, and validation-score reproduction. KC1 equal allocation and budget-aware prompting have the exact same recomputed accuracy, 365/422; their different saved decimal strings are rounding, not a measurable accuracy difference. AIDE has 366/422 and fixed schedule 362/422.

Still open: independently held-out performance, variability over repeated agent runs, the previously identified KC1 duplicate-pattern issue, and whether every intermediate search candidate obeyed the task. Validation was used for search selection, so reproducing its score does not remove validation-selection optimism. The label-permutation check tests model dependence on validation labels; it does not by itself prove every form of leakage impossible. The source review supplies the additional fitting/data-flow evidence.

No original selected code or experimental result was changed. All training/validation datasets used here contain zero missing values, so robustness probes add information beyond the original evaluations.

## Reproduce the dynamic checks

From the project root, with dependencies installed:

```sh
uv run python scripts/audit_selected_solutions.py \
  --output reports/selected_solution_audit_fresh
```

This performs 24 local replays and writes raw audit evidence in a new directory. It uses no API key and no paid model calls. For interrupted audits, use the same output directory with `--resume`. The narrative findings in this document are the manual source review of the source hashes recorded alongside this audit.
