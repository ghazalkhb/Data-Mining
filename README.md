# Token-Budget ML Agent Baselines

EECS 6412 Data Mining, Fall 2026 — Group P09 (Ghazal Khodabandeh, Sara Fehresti).

This project studies how an LLM-based machine-learning agent should spend a fixed token budget. Every method gets the same budget of **50,000 input + output tokens per run**, the same model (`claude-sonnet-5-5`), at most 10 experiment attempts, the same frozen data splits and seed 42. This repository contains seven baselines, a shared fail-closed token-accounting harness, frozen experiment protocols, independent test evaluation and all result reports. The midterm report describes the methods and results; Appendix A of the report mirrors this README.

## Baselines

| # | Baseline | Agent | Budget strategy | Code |
| --- | --- | --- | --- | --- |
| B1 | `aide_capped` | AIDE | Runs AIDE's search with an external total-token cap. | `baselines/aide_capped/` |
| B2 | `equal_allocation` | AIDE | Releases B/N tokens per attempt; unused tokens carry forward. | `baselines/equal_allocation/` |
| B3 | `fixed_schedule` | AIDE | Development-selected weights `[4,4,3,3,2,2,1,1,1,1]`, frozen before evaluation. | `baselines/fixed_schedule/` |
| B4 | `budget_aware` | AIDE | Tells the model the remaining budget at every call; it may stop itself. | `baselines/budget_aware/` |
| B5 | `feedback_heuristic` | AIDE | Scales each attempt's share by 1.5 after an improvement, 0.75 after two misses. | `baselines/feedback_heuristic/` |
| B6 | `zebra` | AIDE | ZEBRA (arXiv:2605.20485): one controller call elicits utility curves; water-filling splits explore/refine. | `baselines/zebra/` |
| B7 | `sela` | SELA (MetaGPT) | Official SELA (arXiv:2410.17238) tree search, run under the same strict token cap. | `sela_baseline/` |

All AIDE-based baselines share a pinned copy of [WecoAI AIDE](https://github.com/WecoAI/aideml) (`third_party/aideml/`, MIT licence) and differ only in the per-attempt token ceiling.

## Results (test split, seed 42, one run per cell)

| Policy | California Housing RMSE ↓ | Credit G accuracy ↑ | KC1 accuracy ↑ |
| --- | ---: | ---: | ---: |
| B1 Capped AIDE | 0.4164 | 72.0% | 86.26% |
| B2 Equal allocation | 0.4326 | 72.0% | 86.49% |
| B3 Fixed schedule | 0.4046 | 73.5% | 85.78% |
| B4 Budget-aware prompting | 0.3995 | 72.0% | 85.78% |
| B5 Feedback heuristic | 0.4255 | 75.5% | 85.55% |
| B6 ZEBRA (adapted) | 0.4028 | 72.0% | 86.26% |
| B7 SELA (capped) | 0.4202 | 71.0% | 86.97% |

Single-seed results are descriptive, not a ranking. See the saved accounting and method reports under `reports/` for token usage and evaluation details.

## Midterm report

The IEEE report PDF and editable Overleaf source are in [`submission/`](submission/README.md). The report includes the evaluation results and a code-use appendix. All three raw datasets are in `Data/`.

## Repository layout

- `baselines/` — B1–B6 policies, shared runner and capped backend (`common/`), configs, tests
- `sela_baseline/` — B7: SELA adapter with the token cap, environment setup, offline self-test, test replay
- `protocols/` — frozen protocol `midterm_v1` and the amendments that added each later method (`amendment_feedback_heuristic_v1`, `amendment_zebra_v1`, `amendment_sela_v1`, `amendment_sela_v2`), each with SHA-256 checksums
- `scripts/` — independent test evaluation and audit tools
- `reports/` — result reports (`report.md` + `results.json` for each evaluation)
- `Data/` — raw datasets
- `third_party/aideml/` — pinned upstream AIDE

Run outputs (`runs/`) and prepared splits (`prepared_data/`) are generated locally and ignored by Git. Run outputs are shared separately because they are large.

## Datasets

| Dataset | File in `Data/` | Source | Rows | Task, metric |
| --- | --- | --- | ---: | --- |
| California Housing | `california_housing.csv` | scikit-learn `fetch_california_housing` | 20,640 | regression, RMSE |
| Credit G | `dataset_31_credit-g.arff` | [OpenML 31](https://www.openml.org/d/31) | 1,000 | binary, accuracy |
| KC1 | `kc1.arff` | [OpenML 1067](https://www.openml.org/d/1067) | 2,109 | binary, accuracy |

`uv run python -m baselines prepare` creates the 60/20/20 train/validation/test splits (seed 42). The agent receives train and validation only; test is used once, by the independent evaluator.

## Setup (B1–B6)

Requirements: Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --frozen --group dev
uv run python -m baselines prepare
uv run pytest -q          # one known stale fixture fails (test_selection, KeyError: 'provider')
```

## Running (paid API calls)

Put the key in the shell only, never in a file:

```sh
export ANTHROPIC_API_KEY="..."
```

B1–B4 (also runs the 54 fixed-schedule development runs):

```sh
uv run python -m baselines run-all \
  --config baselines/configs/anthropic_sonnet_50k.json \
  --run-root runs/reproduction_50k
```

B5 and B6 (`check` verifies hashes and splits without any API call):

```sh
uv run python -m baselines.feedback_heuristic check
uv run python -m baselines.feedback_heuristic run-all --run-root runs/feedback_heuristic_v1
uv run python -m baselines.zebra check
uv run python -m baselines.zebra run-all --run-root runs/zebra_v1
```

## SELA (B7, separate Python 3.11 environment)

MetaGPT requires Python < 3.12. The setup script clones MetaGPT, pins it to commit `b710365` (the last commit touching SELA; newer versions drop the task requirement from SELA's code prompts) and installs it with the overrides in `sela_baseline/overrides.txt`:

```sh
sh sela_baseline/setup_sela.sh                         # builds ~/sela (no cost)
~/sela/venv/bin/python -m sela_baseline.selftest       # real SELA code + fake model (no cost)
~/sela/venv/bin/python -m sela_baseline.run check      # hashes, splits, environment (no cost)
caffeinate -i ~/sela/venv/bin/python -m sela_baseline.run run-all --run-root runs/sela_v2   # paid
```

`caffeinate -i` keeps a Mac awake during the run; omit it on other systems.

## Independent test evaluation (no API calls)

```sh
uv run python scripts/evaluate_original_test_splits.py      # B1–B4
uv run python scripts/evaluate_feedback_heuristic_test.py   # B5
uv run python scripts/evaluate_zebra_test.py                # B6
~/sela/venv/bin/python -m sela_baseline.evaluate            # B7
```

Each refits the validation-selected program on the training split in an isolated process, gives it feature-only test rows, and scores it with labels it never sees. Results are written to `reports/<name>/report.md` and `results.json`.

## Rules for new experiments

1. Add every new method or setting change as a named amendment in `protocols/`, with checksums, and commit it **before** any paid run.
2. Never rerun a failed cell into the same folder or with a fresh budget without an amendment; report failed runs and their token cost.
3. Every run writes a token ledger (`tokens.jsonl`) that must reconcile with the run total.
4. Do not modify files fingerprinted by `protocols/midterm_v1/`.

## Reproducibility status

The clean-environment audit is in `reports/accounting_reproducibility_v1/report.md`. Frozen-protocol verification: `uv run python scripts/freeze_experiment_protocol.py verify` (requires the original run folders under `runs/`).

## Licence and data

The vendored AIDE code includes its upstream MIT licence. Check each dataset's source terms before redistribution.
