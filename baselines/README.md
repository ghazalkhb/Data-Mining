# Token-budget baselines

## Frozen controls for subsequent comparisons

The post-pilot protocol is in [protocols/midterm_v1/PROTOCOL.md](../protocols/midterm_v1/PROTOCOL.md). It freezes the original agent pilot and the separate grouped KC1 frozen-program sensitivity analysis, including exact data/config/code fingerprints, primary metrics, one evaluation seed, candidate schedules, and prospective failure rules. It was recorded after the existing outcomes and is not a preregistration of them.

Before subsequent comparisons, run the local conformance check:

```sh
uv run python scripts/freeze_experiment_protocol.py verify
```

For an original-pilot-format saved agent result:

```sh
uv run python scripts/freeze_experiment_protocol.py check-result \
  --result runs/all_baselines_anthropic_50k_v2/evaluation/credit_g/aide_capped/seed42/result.json
```

These commands make no API calls. The check covers frozen configuration and accounting; program auditing and independent scoring are separate. The generic CLI below does not automatically invoke the verifier. Use the frozen 50k Anthropic configuration in `protocols/midterm_v1/agent_config.json` and the appropriate copied frozen schedule for direct reproduction. The default 100k/OpenAI config is outside this version. Do not replace a failed logical run with a fresh-budget restart without documenting an amendment beforehand.

Four implementations share a pinned copy of [WecoAI AIDE](https://github.com/WecoAI/aideml), commit `ad73d227af481bea3de06f884f41b2993dd6453a`. The upstream files and MIT license are in `third_party/aideml/`; the runner verifies their hashes before importing them. This is the actual AIDE tree-search agent, rather than an approximation of its search algorithm.

| Folder | Intervention |
| --- | --- |
| `aide_capped/` | External total-token cap; upstream draft/debug/improve selection and feedback are preserved. |
| `equal_allocation/` | Equal token entitlements for a predefined number of experiment attempts. |
| `fixed_schedule/` | Weighted entitlements selected on development datasets, frozen before evaluation. |
| `budget_aware/` | AIDE with remaining-budget information at every model call; no iteration allocator. The LLM controls solution scope, response length, and optional early stopping. |

The shared harness changes only the transport, stopping, task specification, and installed-package description. Search defaults remain AIDE's five initial drafts, 0.5 debugging probability, maximum debug depth three, and greedy improvement of the best good solution. Generation and feedback use the same configurable model. AIDE's own plan/code extraction retries remain in place and are charged. No extra LLM judge, metric-inference call, final report, or unmetered model call is added.

## Setup and data

Run from the project root with Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/):

```sh
uv sync --group dev
uv run python -m baselines prepare
uv run pytest -q
```

`prepare` reads the CSV and two ARFF files already in `Data/`. It writes deterministic 60% training, 20% validation, 20% test splits in `prepared_data/`, stratifying classification tasks. Each task has a source checksum, row-index manifest, and explicit target. All baselines use the same splits. Test data is withheld from the agent workspace. Preparation refuses to overwrite an existing destination.

The [October 30 clean-environment audit](../reports/accounting_reproducibility_v1/report.md) verified locked installation, exact split regeneration, and all 12 selected programs' predictions in a fresh venv/cache. It also found one stale synthetic fixture in `baselines/tests/test_selection.py` that omits `provider`; the unmodified full suite has 62 passes and one failure. An [explicit test-only correction](../reports/accounting_reproducibility_v1/clean_environment_verified/fixture_correction.patch), evaluated as a separate copy, gives 63 passes. The frozen original remains preserved. See that audit for complete commands, logs, failed-attempt preservation, and unknown-usage accounting.

| Task directory | Target | Validation metric |
| --- | --- | --- |
| `prepared_data/california_housing` | `MedHouseVal` | RMSE, minimize |
| `prepared_data/credit_g` | `class` | Accuracy, maximize |
| `prepared_data/kc1` | `defects` | Accuracy, maximize |

Accuracy is an explicit initial project choice; KC1 is imbalanced. Change the task metric consistently before experiments if your study requires another metric. California housing targets retain scikit-learn's units of $100,000.

## Run the baselines

The default configuration sets 100,000 total tokens, 10 attempts, a 4,096 output-token ceiling per call, and a 300-second execution timeout. These are configurable research defaults, not tuned settings. Use a model snapshot available to your account and freeze the same config across comparisons.

Choose provider and model in the config. The live adapters use OpenAI Responses with its [input-token counting endpoint](https://developers.openai.com/api/reference/python/resources/responses/subresources/input_tokens/methods/count), or Anthropic Messages with its [token-count endpoint](https://docs.anthropic.com/en/docs/build-with-claude/token-counting). Both count the prompt and tool schema before generation and cap output tokens; there is no approximate-tokenizer fallback. Export the matching `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. Live runs make paid calls.

```sh
uv run python -m baselines run --baseline aide_capped \
  --task prepared_data/california_housing --output runs/california/aide/seed42 --seed 42

uv run python -m baselines run --baseline equal_allocation \
  --task prepared_data/california_housing --output runs/california/equal/seed42 --seed 42

uv run python -m baselines run --baseline budget_aware \
  --task prepared_data/california_housing --output runs/california/aware/seed42 --seed 42
```

Pass `--config path/to/config.json` to use your shared experiment settings. Runs refuse to reuse an existing output directory. Python and NumPy seeds control local search and data operations; remote model sampling is not guaranteed deterministic.

## Select and freeze a fixed schedule

Do not label a hand-chosen schedule “best.” The selector must receive actual, balanced development results. Three candidate schedules are provided: uniform, front loaded, and refinement reserved. All use forward carry, as does equal allocation. Schedule weights must have one entry per configured attempt.

For example, reserve California housing for evaluation and use credit-g and KC1 only for development:

```sh
uv run python -m baselines tune \
  --tasks prepared_data/credit_g prepared_data/kc1 \
  --seeds 42 43 44 --output runs/schedule-development

uv run python -m baselines run --baseline fixed_schedule \
  --task prepared_data/california_housing \
  --frozen-schedule runs/schedule-development/frozen_schedule.json \
  --output runs/california/fixed/seed42 --seed 42
```

`tune` runs every candidate/task/seed combination, then selects the lowest mean rank across development task/seed pairs. Ranking avoids mixing RMSE and accuracy scales. Ties use average ranks and then lexical ordering of weights. A missing valid solution receives the worst rank; all-missing candidates cannot produce a frozen result. API errors, unknown usage, budget violations, unbalanced comparisons, and duplicate results are rejected. Development search cost is separate from each evaluation run's budget and is retained in its own logs.

`frozen_schedule.json` records the selected weights, shared experiment settings, source hashes, mean ranks, and evidence checksums. Its output cannot overwrite an existing file. Evaluation requires matching experiment settings and a dataset not used in development. To evaluate all three local datasets, use an external development collection, or use a separately selected leave-one-dataset-out schedule for each evaluation task and report that protocol. The example above makes California housing the only evaluation dataset.

You can select from already completed development results using:

```sh
uv run python -m baselines freeze --results runs/schedule-development/*/*/result.json \
  --output runs/another-frozen-schedule.json
```

## Accounting and stopping rules

The budget is **input tokens plus output tokens across all generation and feedback calls**, not output alone. Cached input tokens count at their full token count; output usage includes reasoning tokens. Tool schemas and budget-prompt text count as input. Before generation, the provider counts the full request, and the remaining allowance bounds `max_output_tokens`. A call is refused if its input and at least one output token cannot fit. Token-count requests generate no model output and are logged indirectly through each generation's preflight count; this budget measures generation usage, not HTTP request count or wall time.

Equal allocation unlocks `B/N` tokens per attempt. Integer remainder tokens go to the earliest attempts. Unused allowance rolls forward; future allowances cannot be borrowed. A partial attempt's consumed tokens stay charged, and its incomplete node cannot enter the search journal. If feedback no longer fits, the executed script and output are retained in `attempts.json`, but the node is not scored. An attempt with too little allowance is skipped; later attempts can use its carried balance. Any balance after the final attempt expires. Fixed schedules use the same rule, with integer allowances determined by largest-remainder rounding of frozen weights.

AIDE capped and budget-aware runs have the whole budget available at every attempt and stop when the next request cannot fit. All policies also share the predefined iteration limit. The aware policy adds remaining-budget information to both code and feedback calls and lets the model return `BUDGET_STOP` on code calls. It retains AIDE's node selection so the comparison isolates budget information rather than a different search agent.

Usage is committed before validating text or tool outputs, including truncated and invalid responses. Automatic SDK retries are disabled. If a generation response is lost or has no usage, its full reservation is charged conservatively and the run stops with unknown usage; this run is unsuitable for exact-budget comparisons. A provider preflight/usage mismatch is an error, not a silently accepted overspend. Unused tokens are never reported as spent simply to make totals look equal.

## Outputs and verification

Each run writes `result.json`, `config.json`, `tokens.jsonl`, `attempts.json`, `journal.json`, `best_solution.py` when a valid node exists, and an execution workspace. Frozen-schedule evaluation also copies its schedule artifact. `result.json` records used tokens, exactness, stopping reason, completed attempts, source/split checksums, upstream commit, and best validation score. The ledger contains per-call counts, response IDs, and cumulative usage. Generated code executes locally using AIDE's timeout-controlled interpreter; it is not an OS sandbox.

Tests use scripted provider responses and the actual upstream AIDE agent/interpreter. They check policy arithmetic, carry-forward behavior, exact preflight requests, rejected prompts, truncated/invalid responses, transport failures, real code execution and feedback, disjoint data splits, and development-only schedule selection.

The reported validation metric is extracted by AIDE's upstream feedback LLM. These implementations do not claim measured superiority, a tuned winning schedule, or independent hidden-test scores. For final research reporting, independently score each selected solution on the withheld test split using its required `predict(X)` function, and report repeated seeds, tokens actually consumed, failures, and development tuning cost. No paid evaluation results are included in this implementation.

## Run the full comparison matrix

Once the key is available in the shell, use:

```sh
uv run python -m baselines run-all
```

This performs 12 evaluation runs at seed 42. Before each fixed-schedule evaluation, it tunes on the other two datasets using three candidate schedules and development seeds 42, 43, and 44, then freezes that fold's schedule. Set `--development-seeds` to change this. Reports are written to `runs/all_baselines/report.md` and `report.json`; per-run ledgers/results and frozen schedules are saved alongside them. The markdown report is regenerated after successful completion. The development tuning runs have their own token cost in addition to the 12 evaluation caps. For a lower-cost smoke run, pass a smaller config file and fewer `--development-seeds`.

Use Anthropic with `uv run python -m baselines run-all --provider anthropic --model claude-sonnet-5-5` and export `ANTHROPIC_API_KEY` in that shell. The key is never written to config or run artifacts.
