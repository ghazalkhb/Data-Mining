# Token ledger reconciliation

This audit reads saved records only. It neither calls a model nor changes original attempts.

Known usage means SDK-reported input plus output tokens. Unknown-usage reservations are budget bookkeeping, not verified consumption or billing.

| Scope | Eligible scored results | Ledgers | Known tokens | Unknown calls | Reserved unknown tokens | Accounted tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all_baselines | 0 | 1 | 3,561 | 1 | 5,963 | 9,524 |
| all_baselines_anthropic_50k | 0 | 1 | 7,227 | 1 | 2,773 | 10,000 |
| all_baselines_anthropic_50k_v2 | 66 | 71 | 3,224,718 | 1 | 2,273 | 3,226,991 |

All known-event input/output sums, recorded cumulative totals, per-iteration allowances, output reservations, total caps, and completed result totals were checked. Scope totals include failed and partial ledgers, not just successful result files. Earlier diagnostic roots are separate from the main reported experiment. No provider response ID was duplicated across saved ledgers.

## Failed and partial attempts

8 failed/partial directories were preserved byte-for-byte in [failed_and_partial_attempts.tar.gz](failed_and_partial_attempts.tar.gz), with source-file hashes in preserved_files.json. Originals were retained. Budget exhaustion with a valid selected solution is normal stopping, not automatically a failure.

One interrupted recovery directory has attempts.json but no token ledger. Its 11,991-token metadata total is consistent with the total in a sibling partial ledger, and that sibling's attempt snapshot lags its ledger. The record cannot prove a separate additional API charge, so these attempt-only numbers are not added to verified usage. Both records and the attribution uncertainty are preserved.

## Unknown usage

- `runs/all_baselines/schedule_development/exclude_california_housing/uniform/credit_g/seed42`, iteration 0: BadRequestError; reservation 5,963 tokens; provider usage unavailable.
- `runs/all_baselines_anthropic_50k/schedule_development/exclude_california_housing/uniform/credit_g/seed42`, iteration 1: BadRequestError; reservation 2,773 tokens; provider usage unavailable.
- `runs/all_baselines_anthropic_50k_v2/schedule_development/exclude_kc1/refinement_reserved/california_housing/seed43.invalid_previous_2`, iteration 3: APITimeoutError; reservation 2,273 tokens; provider usage unavailable.

Two diagnostic calls report BadRequestError and the main experiment has one timeout. A rejected request's reserved allowance must not be described as an observed model generation or a confirmed charge. The provider's billing outcome is not inferred from these reservations.

## Recovery costs versus caps

- `all_baselines_anthropic_50k_v2/schedule_development/exclude_kc1/refinement_reserved/california_housing/seed42`: 72,140 ledger-accounted tokens across recovery records; nominal single-run cap 50,000. Any orphan metadata is excluded from this sum.
- `all_baselines_anthropic_50k_v2/schedule_development/exclude_kc1/refinement_reserved/california_housing/seed43`: 85,330 ledger-accounted tokens across recovery records; nominal single-run cap 50,000. Any orphan metadata is excluded from this sum.

The successful evaluation cells each satisfy their individual 50,000-token cap. Historical development recovery costs can exceed one logical cell's nominal cap even though each physical ledger fits its own allowance. These recoveries predate the prospective no-restart rule; disclose the extra development cost and success-conditioned recovery, rather than asserting that every development cell used at most 50k including retries. No evaluation retries were found in the main pilot.

The result is an artifact-level reconciliation, not a provider invoice reconciliation. Unknown usage and the orphan metadata prevent a claim of perfectly complete actual billing. See summary.json and per-call CSVs for the exact scope.
