# Amendment: 100,000-token budget for B5, B6 and B7 — v1

Date written: December 8, 2026. Status: **frozen before any live run under this amendment.** A named amendment to `protocols/midterm_v1/`. No file fingerprinted by `midterm_v1`, `amendment_feedback_heuristic_v1`, `amendment_zebra_v1` or `amendment_sela_v2` is changed.

Owner: Sara Fehresti (B5, B6, B7). Ghazal Khodabandeh runs B1–B4 at the same budget under her own amendment; B1 (capped AIDE) is the reference point for these runs.

## Why

At 50,000 tokens the token ledgers showed three budget-driven effects (reports `feedback_heuristic_test_v1`, `zebra_test_v1`, `sela_test_v2`):

- B5 released less than one full agent step per attempt (release 3,100–5,000 vs step cost 5,159–7,491) and spent 57–61% of its tokens in aborted attempts.
- B6's controller anchored on the 6,500-token step estimate in its prompt.
- B7 fits one SELA simulation (45–49k tokens) in 50,000, so its tree search never started.

This amendment doubles the budget to see how each method behaves when that constraint loosens. Questions to check (not to assume): does B5's aborted-attempt waste drop when its base release (100,000 / 10 = 10,000) exceeds one step's cost; does B6's controller still anchor on 6,500; do two or more SELA simulations fit so the tree search starts.

## What changes

One value: `total_tokens` = **100,000** (was 50,000), in `protocols/amendment_budget100k_v1/agent_config.json`. That file is a copy of `protocols/midterm_v1/agent_config.json` with only this value changed; `check` verifies that every other key is identical.

## What stays the same

Everything else in `midterm_v1` and in each method's own amendment:

- Model `claude-sonnet-5-5`; the budget counts input + output tokens of every call, including retries and ZEBRA's controller call; at most **10 attempts** per run; 4,096 output tokens per call; 300 s code timeout; zero SDK retries.
- AIDE defaults (5 drafts, debug probability 0.5, maximum debug depth 3); B6 still sets `num_drafts` from its split, as in `amendment_zebra_v1`.
- B5 rule unchanged (fair share × 1.5 after an improvement, × 0.75 after two misses, last attempt releases the rest).
- B6 unchanged, **including the step-cost estimate of 6,500 tokens** in the controller prompt and in the draft-count conversion.
- B7: pinned MetaGPT commit b710365, `sela_baseline/overrides.txt`, SELA defaults (10 rollouts, max depth 4), selection of the finished node with the best validation score, the `sela_v2` text-block fix.
- Data, 60/20/20 splits (seed 42), metrics, the agent never sees the test split, evaluation seed 42, failure rules.

## Decisions (settled with Sara on December 8, 2026)

1. Only the total budget changes; the 10-attempt cap stays.
2. ZEBRA's step-cost estimate stays at 6,500.
3. B1 at 100,000 is run by Ghazal as the reference point; B1–B4 are outside this amendment.
4. Seed 42 only (n = 1 per cell). Other seeds need their own amendment.
5. Token cost approved by the professor: at most 9 runs × 100,000 = 900,000 tokens for this amendment.

## Deviations and disclosures

- This experiment was designed **after** seeing the 50,000-token results of all seven baselines (test scores and ledgers). B5 and B6 themselves were designed after pilot results (see their amendments).
- With 10 attempts and steps of roughly 5,000–10,000 tokens, B5 and B6 may hit the attempt cap before the budget is spent. This is reported either way, with the unspent tokens.
- ZEBRA's controller now sees "Total agent budget: 100000" in its prompt; the 6,500 step estimate it sees is unchanged. Any change in its split mixes the budget effect with its anchoring; both are reported.
- SELA's rollout cap (10) is unchanged; at about 45–49k tokens per simulation the budget, not the rollout cap, is expected to stop it.
- Docstrings in `baselines/zebra/controller.py` and `sela_baseline/run.py` still say "50,000". They are text only; the budget comes from the config passed in. Those files are left unchanged so their earlier fingerprints still hold.

## Implementation

New files only:

- `protocols/amendment_budget100k_v1/agent_config.json` — the 100,000-token config.
- `baselines/budget100k/conformance.py` — offline `check`: these hashes, config equals `midterm_v1` except `total_tokens`, `midterm_v1` split hashes.
- `baselines/budget100k/__main__.py` — B5 and B6: calls the unchanged `run_one` of `baselines.feedback_heuristic` and `baselines.zebra` with the 100,000-token config. Refuses an existing cell folder; never restarts a failed cell.
- `sela_baseline/budget100k.py` — B7: runs the unchanged `sela_baseline.run.worker` in its own process with its config path set to the amendment config. Adds an offline `selftest` (real SELA code and data, fake Claude whose replies start with a thinking block).
- `scripts/evaluate_budget100k_test.py` — the test scorer, **frozen here before any paid run**. B5/B6: the unchanged isolated worker and `score_predictions` of `scripts/evaluate_original_test_splits.py`. B7: the unchanged replay worker and label normalisation of `sela_baseline/evaluate.py` (run with the SELA Python), scored with the same `score_predictions`. Admission: amendment config (B6: only `search.num_drafts` may differ and must equal ZEBRA's recorded choice), seed 42, evaluation role, frozen splits, exact usage, every ledger reconciles, all charged tokens (B6: controller + agent) at most 100,000; for SELA also the `sela_v2` split checks (train/dev frozen, test never given). Missing or failed cells are reported, never retried or substituted. API keys are removed from the environment. Dry-run offline on fake runs before freezing: admission rejected runs with a changed config, accepted runs with the amendment config, scored B5, B6 and SELA cells, and reported missing cells.
- `baselines/tests/test_budget100k.py` — offline tests with a fake Anthropic client (thinking block before every text/tool block) through the real AIDE agent: B5 and B6 stay within 100,000, ledgers reconcile, a solution is selected, the test split never reaches the agent workspace, B5's first release is 10,000, ZEBRA's prompt shows 100000 and 6500, the parse-failure path uses ZEBRA's predeclared fallback, and an existing cell folder is refused before any call.

Run folder layout: `runs/budget100k_v1/evaluation/<task>/<method>/seed42` with method `feedback_heuristic`, `zebra` (plus `seed42_zebra`) or `sela`.

## Commands

Offline checks (no API calls):

```sh
uv run python -m baselines.budget100k check
uv run pytest -q baselines/tests/test_budget100k.py
~/sela/venv/bin/python -m sela_baseline.budget100k check
~/sela/venv/bin/python -m sela_baseline.budget100k selftest --task credit_g
```

Paid runs (Sara runs these herself, key exported in the shell only, fresh run root):

```sh
caffeinate -i uv run python -m baselines.budget100k run-all --run-root runs/budget100k_v1
caffeinate -i ~/sela/venv/bin/python -m sela_baseline.budget100k run-all --run-root runs/budget100k_v1
```

## If a run fails

Never rerun into the same folder or with a fresh budget. Read `result.json` and the worker log first. Network or provider cause: report the cell as failed. Harness bug: fix it, write `amendment_budget100k_v2`, keep the failed folder, report its tokens as recovery cost.

## Evaluation and reporting

Test scoring uses `scripts/evaluate_budget100k_test.py` (above) and writes `reports/budget100k_test_v1/report.md` and `results.json`:

```sh
uv run python scripts/evaluate_budget100k_test.py --runs runs/budget100k_v1
```

The report shows each method at 50,000 tokens (from `feedback_heuristic_test_v1`, `zebra_test_v1`, `sela_test_v2`) next to 100,000 tokens. Report the token ledgers, not only scores: completed vs aborted attempts, step cost, waste, stages reached, ZEBRA's split and draft count, number of SELA simulations. No rankings or significance claims. Limitations: n = 1, KC1 train/test pattern overlap (also report balanced accuracy and positive-class recall), B5/B6 designed after pilot results, SELA settings differ from its paper.
