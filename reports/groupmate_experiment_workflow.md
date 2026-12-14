# Token-budget baseline experiment: workflow and results

This note records the steps used for our project so they can be repeated. The saved experiment used California Housing, German Credit (Credit G), and KC1; four policies; and Anthropic Claude Sonnet 5.5. Live model calls cost money.

## Steps followed

1. **Set up the project and data.** Install the locked dependencies with `uv sync --frozen --group dev`. The raw California Housing CSV and Credit G/KC1 ARFF files are in `Data/`. Prepare common 60/20/20 train/validation/test splits with `uv run python -m baselines prepare`. The prepared data and row manifests are in `prepared_data/`; the agent only receives train and validation data.

2. **Implement the four conditions.** All use the pinned AIDE search and feedback implementation. The conditions are: AIDE under an external total-token cap; equal allocation over ten attempts with unused allowance carried forward; a fixed schedule selected on development datasets and then frozen; and budget-aware prompting that tells the agent its remaining tokens while preserving AIDE's search policy.

3. **Freeze the experiment settings.** The saved configuration uses 50,000 input-plus-output tokens per final run, ten attempts, a 4,096-token per-response output ceiling, seed 42, and Claude Sonnet 5.5. Fixed schedules were selected from three candidates using leave-one-dataset-out development runs with seeds 42, 43, and 44. The selected weights were `[4,4,3,3,2,2,1,1,1,1]` for each target. The protocol and checksums are in `protocols/midterm_v1/`.

4. **Run the agent comparisons.** The main results are under `runs/all_baselines_anthropic_50k_v2/`. They include 12 final runs (four policies × three datasets) and 54 accepted schedule-development runs. Preserve failed and partial attempts and their token records; do not silently restart a failed run with a new budget. Provide `ANTHROPIC_API_KEY` through the shell environment, never in a config or shared file. The full matrix includes substantial paid development calls in addition to the final runs.

5. **Validate and analyze.** Independently score the validation-selected programs on the held-out original test splits, audit the code and data flow, inspect KC1's repeated feature patterns, and run a separate grouped-split KC1 sensitivity check. Then reconcile token ledgers and reproduce the data splits and predictions in a clean virtual environment. These checks used local computation and made no additional model calls.

## Main test results

| Policy | California Housing RMSE ↓ | Credit G accuracy ↑ | KC1 accuracy ↑ |
|---|---:|---:|---:|
| Capped AIDE | 0.4164 | 72.0% | 86.26% |
| Equal allocation | 0.4326 | 72.0% | **86.49%** |
| Fixed schedule | 0.4046 | **73.5%** | 85.78% |
| Budget-aware prompting | **0.3995** | 72.0% | 85.78% |

These are single-seed results, so they show observed outcomes rather than reliable policy rankings or statistical significance. KC1 is imbalanced: the training-majority reference reaches 84.60% accuracy, while positive-class recall across policies is low. Grouped KC1 test accuracy was 85.07%–86.02%; this was a local retraining sensitivity check, not a new agent comparison.

## Reproduction and important caveats

From the project root, the locked setup and frozen-control check are:

```sh
uv sync --frozen --group dev
uv run python -m baselines prepare
uv run python scripts/freeze_experiment_protocol.py verify
```

For a fresh full run, set the key in your shell and use a new output path:

```sh
export ANTHROPIC_API_KEY="<your key>"
uv run python -m baselines run-all \
  --config baselines/configs/anthropic_sonnet_50k.json \
  --data-root prepared_data \
  --run-root runs/reproduction_50k \
  --seed 42 --development-seeds 42 43 44
```

This makes paid calls for both development and final runs. For the exact frozen schedules and settings used in our completed experiment, see `protocols/midterm_v1/` and the existing artifacts under `runs/all_baselines_anthropic_50k_v2/`. The preparation command refuses to overwrite existing prepared data, so use a fresh destination if preparing a second copy.

The final comparison has one agent seed per policy/dataset; more seeds would be needed to estimate run-to-run variability. KC1 has substantial exact feature overlap in the original split, so the grouped sensitivity results should be described separately. The code audit also found a missing-coordinate failure in budget-aware Housing and an internal early-stopping concern in fixed-schedule Housing. The token audit reconciles all final-run caps, but historical recovery costs exceed one nominal budget in two development cells, and actual provider billing for three calls with unknown usage could not be verified. The unmodified test suite has one stale fixture failure (62 passed, 1 failed); the clean-environment report documents it.

## Useful project records

- Full baseline workflow and implementation details: `baselines/README.md`
- Frozen protocol and settings: `protocols/midterm_v1/PROTOCOL.md`
- Original test scores: `reports/original_test_evaluation_v1/report.md`
- KC1 duplicate and grouped-split analyses: `reports/kc1_data_audit/report.md` and `reports/kc1_grouped_sensitivity/report.md`
- Statistical summary: `reports/statistical_summary_v1/report.md`
- Token accounting and clean reproduction: `reports/accounting_reproducibility_v1/report.md`
