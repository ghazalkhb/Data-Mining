# Token-Budget ML Agent Baselines

This project compares four ways to allocate a fixed model-token budget while an ML agent searches for a solution. The implementations share a pinned copy of the upstream [WecoAI AIDE](https://github.com/WecoAI/aideml) agent and a common evaluation harness.

## Baselines

| Baseline | Budget strategy |
| --- | --- |
| `aide_capped` | Runs AIDE's search with an external total-token cap. |
| `equal_allocation` | Splits the available tokens evenly across a fixed number of attempts. |
| `fixed_schedule` | Uses a development-selected schedule frozen before evaluation. |
| `budget_aware` | Tells AIDE the remaining budget at each call and lets the model control solution scope. |

The harness accounts for input and output tokens, including retries. Live runs use paid model APIs.

## Requirements and setup

- Python 3.11–3.13
- [uv](https://docs.astral.sh/uv/)
- An API key for the selected provider when running live experiments

```sh
uv sync --group dev
uv run pytest -q
```

The repository includes the raw benchmark data under `Data/`. Prepare deterministic train, validation, and test splits before running experiments:

```sh
uv run python -m baselines prepare
```

This creates `prepared_data/` locally. The agent receives training data only; test data is reserved for final evaluation. Preparation refuses to overwrite an existing destination.

## Running experiments

See [`baselines/README.md`](baselines/README.md) for commands, configuration, provider setup, output formats, and protocol details. A typical run is:

```sh
export OPENAI_API_KEY="…"  # Or configure ANTHROPIC_API_KEY for Anthropic.
uv run python -m baselines run-all
```

Store credentials in environment variables or a secrets manager. Do not put keys in configuration files or commit them. Live runs incur provider charges.

## Repository layout

- `baselines/` — policies, shared runner, configs, and tests
- `Data/` — source benchmark datasets and dataset notes
- `protocols/` — frozen experiment protocols and checksums
- `scripts/` — audit and analysis utilities
- `reports/` — selected research reports and reproducibility summaries
- `third_party/aideml/` — pinned upstream AIDE source and its MIT license

Generated prepared splits and detailed run outputs are intentionally local and ignored by Git. Follow the frozen protocol when reproducing published results; see [`protocols/midterm_v1/PROTOCOL.md`](protocols/midterm_v1/PROTOCOL.md) and [`reports/submission_readiness.md`](reports/submission_readiness.md).

## Reproducibility status

The clean-environment audit is in [`reports/accounting_reproducibility_v1/report.md`](reports/accounting_reproducibility_v1/report.md). It documents locked installation, data regeneration, prediction reproduction, and a known stale test fixture. Preserve the audit's distinction between the original test result and the separately evaluated fixture correction.

## License and data

The vendored AIDE code includes its upstream MIT license. Check the source and terms for each benchmark dataset before redistribution; this repository retains the data files and their original attribution where available.
