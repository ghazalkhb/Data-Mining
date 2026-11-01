# Accounting and clean-environment reproducibility audit

Audit date: October 30, 2026. This work used saved records and local computation; no paid model calls were made.

## Findings

The 12 successful final agent evaluation runs reconcile with their token ledgers and each satisfies its 50,000-token cap. All available ledger arithmetic, response reservations, iteration allowances, and saved result totals reconcile. No duplicate provider response IDs were found.

Failed and partial artifacts are preserved. There are three recorded calls with unknown provider usage across the whole project, two from earlier diagnostic roots and one from the main experiment. One interrupted directory has attempt metadata without a ledger; its attribution remains uncertain. Two development cells incurred recovery costs above one nominal 50k run budget. Thus the evidence supports per-physical-run cap compliance for recorded calls, not a claim that every logical development cell cost at most 50k including recovery or that actual provider billing is perfectly known.

Installation from the locked dependency set succeeded in a fresh project copy, virtual environment, and dedicated empty uv cache. Fresh data preparation exactly reproduced the existing original split files. All 12 frozen selected programs reproduced all 24 saved validation/test prediction arrays. One stale test fixture is a documented caveat: the original suite has 62 passes and one failure; the suite with a separately corrected test-only copy has 63 passes. Production code and the frozen original test were preserved.

## Ledger scope and totals

Known tokens are SDK-reported input plus output counts. Unknown reservations are conservative token-budget bookkeeping, not confirmed generation or billing.

| Scope | Known usage tokens | Calls with unknown usage | Reserved tokens with unknown usage | Accounted total (known + reservations) |
| --- | ---: | ---: | ---: | ---: |
| Main experiment, including failed/partial ledgers | 3,224,718 | 1 | 2,273 | 3,226,991 |
| Earlier diagnostic roots combined | 10,788 | 2 | 8,736 | 19,524 |
| All saved API-ledger roots | 3,235,506 | 3 | 11,009 | 3,246,515 |

The main experiment's known usage consists of 591,436 final evaluation tokens and 2,633,282 development/recovery tokens. The earlier diagnostic roots are `runs/all_baselines/` and `runs/all_baselines_anthropic_50k/`. Their failed calls are not final evaluation results, but their known costs remain part of project-wide accounting.

Across all roots there are 942 recorded generation attempts, 73 ledger files, and 74 physical attempt directories. Of these, 66 have eligible scored results (54 accepted development runs and 12 final evaluations), five have error result files, and three have no final result. One of the three partial directories also lacks a ledger.

Unknown calls:

- Earlier 100k diagnostic run: `BadRequestError`, reservation 5,963 tokens.
- Earlier 50k diagnostic run: `BadRequestError`, reservation 2,773 tokens.
- Main development recovery: `APITimeoutError`, reservation 2,273 tokens.

A rejected request's reservation is not evidence that the model generated those tokens or that the provider billed them. Provider invoice/usage records would be needed to resolve billing. The audit does not contact the provider or infer a dollar charge.

## Historical recovery costs and partial metadata

Two logical development cells in the KC1-excluded fold, refinement-reserved schedule, California Housing, have multiple physical recovery directories:

| Logical cell | Known tokens in available ledgers | Unknown reservation | Ledger-accounted total | Nominal single-run budget |
| --- | ---: | ---: | ---: | ---: |
| Seed 42 | 72,140 | 0 | 72,140 | 50,000 |
| Seed 43 | 83,057 | 2,273 | 85,330 | 50,000 |

Each physical recorded attempt fits its own allocation/cap, but their recovery aggregates exceed one budget. These historical recoveries occurred before the prospective no-restart protocol freeze. Report their additional development cost and the use of accepted recovery results; do not label them as exact 50k total logical-cell experiments including recovery. No recovery retries were found among the main 12 final evaluation cells.

The seed-42 orphan directory `seed42.interrupted_partial_1` has 11,991 tokens in `attempts.json` but no response-level ledger. A sibling partial ledger also totals 11,991 tokens, while its own attempt snapshot totals 9,092, consistent with snapshots split or lagging during interrupted recovery. That does not prove an additional distinct provider charge. The orphan metadata is preserved and explicitly excluded from new verified-token additions to avoid unsupported double counting. It also prevents a claim that unlogged consumption is known to be zero.

## Preservation

Eight failed/partial directories were saved in [failed_and_partial_attempts.tar.gz](ledgers/failed_and_partial_attempts.tar.gz). All 51 archived regular files were verified against the original file bytes; the originals remain in place. The archive includes failed results, ledgers where present, attempt/journal snapshots, source/working files where present, and their workspace inputs.

- [Per-file preservation hashes](ledgers/preserved_files.json)
- [Archive hash and directory inventory](ledgers/preserved_attempts.json)
- [Per-attempt reconciliation](ledgers/attempts.csv)
- [Per-generation records](ledgers/generation_calls.csv)
- [Unknown-usage records](ledgers/unknown_usage_events.csv)
- [Detailed ledger audit](ledgers/report.md)
- [Structured ledger data](ledgers/summary.json)

## Fresh environment checks

The verified reproduction used a new temporary project directory, a new `.venv`, and a new dedicated uv package cache. No existing `.venv`, user-site packages, or original project `PYTHONPATH` was reused. API credentials were removed from the execution environment. The same host OS, installed uv tool, and base Python interpreter were reused; this is not a fresh OS/container or a cross-platform certification.

After dependency installation, execution was offline with external network connections blocked. No external-network attempts were recorded. Integration tests exercised the real vendored AIDE agent/interpreter using scripted providers; additional tests exercised the actual Anthropic adapter with fake responses, including preflight caps, auto tool selection, and lost-response accounting. Live provider availability, credential validity, current remote-model behavior, and billing were not tested.

| Check | Result |
| --- | --- |
| `uv sync --frozen --group dev` with absent venv/cache | Passed |
| Offline lockfile consistency check | Passed |
| Virtual-environment prefix and disabled user-site check | Passed |
| Original complete test suite | 62 passed, 1 failed: stale synthetic provider fixture |
| Suite with documented separate fixture correction | 63 passed |
| Frozen protocol and implementation hashes | Passed |
| Fresh seed-42 preparation of all three datasets | Manifest and all train/validation/test CSV bytes match |
| Local execution of all 12 original selected programs | Passed |
| Validation and test prediction comparison | All 24 arrays match; regression tolerance 1e-10 |

Recorded environment: Python 3.13.16 on the current macOS host; NumPy 2.5.4, pandas 3.1.0, SciPy 1.18.1, scikit-learn 1.9.1, Anthropic SDK 2.3.0, OpenAI SDK 3.41.0. See [environment output](clean_environment_verified/environment.stdout.txt) and [full execution summary](clean_environment_verified/summary.json). Only this host/Python configuration was tested.

The local refits are deterministic reproduction checks of existing programs, not additional agent seeds. They do not increase n for statistical reporting, alter selected programs, or replace the reported test scores.

## Test-fixture caveat and concrete correction

`baselines/tests/test_selection.py` constructs a synthetic configuration with `model="fake"` but no `provider`, whereas the production signature requires a provider. The saved real experiment configurations already contain `provider="anthropic"`. The original suite therefore fails with `KeyError: 'provider'`; this is an outdated test fixture, not an installation or saved-run runtime failure.

The documented correction adds `"provider": "openai"` to the fake signature. For validation, a separate corrected copy of the same three selection tests was run in place of that original test module; all other original tests were retained. The original pinned test file and production implementation were not edited, and the frozen protocol still verifies.

- [Original failure output](clean_environment_verified/tests.stdout.txt)
- [Exact test-only patch](clean_environment_verified/fixture_correction.patch)
- [Corrected test copy](clean_environment_verified/test_selection_provider_corrected.py)
- [Corrected-suite output](clean_environment_verified/tests_with_fixture_correction.stdout.txt)

Do not claim the unmodified suite has 63 passes. Applying this patch to the frozen checkout should be recorded as a named test-only amendment. The initial failed clean-environment attempt is also preserved under `clean_environment/`; the later `clean_environment_verified/` directory contains the complete check with this explicit caveat.

## Durable reproduction evidence and commands

The clean project/venv is retained at the scratch path in `clean_environment_verified/summary.json`. Prediction arrays, scored outputs, source copies, reports, and logs were additionally exported under [reproduction_artifacts](clean_environment_verified/reproduction_artifacts/); they do not depend on the temporary directory surviving. Export hashes are in [reproduced_files.json](clean_environment_verified/reproduced_files.json). The 259 staged input paths and checksums are listed in [staged_files.json](clean_environment_verified/staged_files.json).

```sh
uv run python scripts/reconcile_token_ledgers.py \
  --output reports/ledger_reconciliation_reproduction

uv run python scripts/check_clean_environment.py \
  --report-root reports/clean_environment_reproduction
```

Use new output paths. The first command reads and preserves existing ledger artifacts; the second downloads locked dependencies into a fresh environment and performs local tests/refits. Package downloads require internet; model execution does not. The second script requires the saved protocol, data, selected-program artifacts, and validation-audit predictions listed in its staging manifest. A source-only package does not contain all prior result evidence needed for this artifact reproduction. Neither command submits a paid model request.

## Remaining limits

Provider billing for unknown calls and the orphan metadata remains unresolved without external usage records. The original full test suite retains its documented fixture issue. The known selected-program robustness/early-stopping caveats, KC1 duplicate-pattern issue, and single-seed uncertainty are unaffected by environment reproduction. The successful checks establish artifact arithmetic and local reproducibility within those stated limits.

[Combined integrity checks](integrity_checks.json) · [Ledger negative checks](ledger_self_checks.json)
