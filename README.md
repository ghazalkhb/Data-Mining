# P09 token budgets for machine learning agents

Companion repository for the EECS 6412 final report by Ghazal Khodabandeh and Sara Fehresti. It contains the experiment harness, policies, pinned configurations, dataset splits, and recorded evaluations.

| Entry | Contents |
| --- | --- |
| [Bank Marketing](reports/bank_marketing_full_v1/report.md) | Nine approaches, two token budgets, and two paired agent seeds |
| [Original dataset comparison](evidence/original_50k/main_results_50k.md) | The 50,000-token comparisons on Housing, German Credit, and KC1 |
| [Bank Marketing split and sensitivity check](reports/bank_marketing_50k_v1/report.md) | Data preparation, test prevalence, and repeated feature patterns |
| [Protocols](protocols/) | Original protocol and policy amendments |

## Rebuild the reported tables

From the repository root, install dependencies and run both offline reporting commands.

```sh
uv sync --frozen --group dev
uv run python scripts/report_bank_full.py
python3 evidence/original_50k/regenerate.py
```

The Bank Marketing command aggregates saved per-run scores. The original comparison checks scoring-plan hashes and reconciles available ledgers. Both commands rebuild tables without API calls. The Bank Marketing experiment plan and CLI are in [plan.json](reports/bank_marketing_full_v1/plan.json) and [run_bank_full.py](scripts/run_bank_full.py). Live runs require an Anthropic credential and charge against the selected budget. Use a separate run directory or checkout for replication.

The included Bank Marketing logs contain run summaries, selected programs, and token traces. The original B5, gated, ZEBRA, and SELA comparisons rely in part on historical evaluation records. Historical files needed to execute every legacy replay and full SELA notebook workspaces are unavailable in this snapshot. Upstream code and the datasets retain their respective licenses and source attribution.

## Candidate-selection follow-up

[Bank Marketing](reports/bank_marketing_candidate_audit_v1/report.md) and the [three original datasets](reports/original_datasets_candidate_audit_v1/report.md) compare the original validation selector with selecting by balanced accuracy for classification or by mean price-band RMSE for Housing. The frozen choices, validation candidate scores and held-out comparisons are included. The analysis uses saved candidate programs and makes no API calls.

To replay the candidate selections in a fresh checkout, run these commands after installing dependencies. The replays refit candidate programs locally and may take several minutes.

```sh
uv run python scripts/audit_bank_candidates.py audit
uv run python scripts/audit_bank_candidates.py holdout
uv run python scripts/audit_original_candidates.py audit
uv run python scripts/audit_original_candidates.py holdout
uv run python scripts/report_original_candidate_audit.py
```

The Bank Marketing holdout command covers AIDE-based approaches. The separately saved SELA follow-up reports its alternate program's replay from the pinned SELA environment. The original-dataset audit covers the 27 runs with available candidate journals.
