# Budget 100k (amendment_budget100k_v1): execution log and ledger analysis

DRAFT. Every number comes from files in `runs/` and `reports/`; the source of each number is named in its section. Seed 42 only, n = 1 per cell. This is a descriptive record: it makes no rankings and no significance claims.

## (a) Execution log

The amendment commit `d7cfac9` was made at 2026-12-08 09:25:36 -0500. All four launch folders were created after it. No commits follow `d7cfac9`. `git status` shows no modified tracked files, only the two untracked report folders. So no code changed between launches. Every launch used a fresh `--run-root`, and every failed folder is kept.

Sources: `result.json`; `zebra_summary.json` for the B6 controller; `tokens.jsonl` and `controller_tokens.jsonl` for API calls. The API-calls column counts charged calls only. A request that was rejected with a 401 error has a request id but no ledger row.

| Launch folder | Folder created | Baseline | Dataset | Start | Status | Cause | API calls | Tokens charged |
|---|---|---|---|---|---|---|---|---|
| `budget100k_v1` | 09:35:11 | B5 | Housing | 09:35:11 | error | AuthenticationError 401 (invalid bearer token) | 0 | 0 |
| | | B5 | Credit G | 09:35:11 | error | same | 0 | 0 |
| | | B5 | KC1 | 09:35:11 | error | same | 0 | 0 |
| | | B6 | Housing | 09:35 | controller_error | same, at the controller call | 0 | 0 |
| | | B6 | Credit G | 09:35 | controller_error | same | 0 | 0 |
| | | B6 | KC1 | 09:35 | controller_error | same | 0 | 0 |
| | | B7 | Housing | 09:35:27 | error | AuthenticationError 401 (invalid x-api-key) | 0 | 0 |
| | | B7 | Credit G | 09:35:31 | error | same | 0 | 0 |
| | | B7 | KC1 | 09:35:35 | error | same | 0 | 0 |
| `budget100k_v1_run2` | 09:46:57 | B5 | Housing | 09:47:12 | iteration_limit | 10 of 10 attempts used | 20 | 79,857 |
| | | B5 | Credit G | 09:52:52 | iteration_limit | same | 20 | 73,522 |
| | | B5 | KC1 | 09:54:58 | iteration_limit | same | 20 | 75,416 |
| | | B6 | Housing | 09:57:24 | iteration_limit | same | 20 + 1 controller | 91,737 (agent 91,030 + controller 707) |
| | | B6 | Credit G | 10:03:09 | iteration_limit | same | 20 + 1 controller | 77,265 (76,563 + 702) |
| | | B6 | KC1 | 10:05:09 | iteration_limit | same | 20 + 1 controller | 77,303 (76,600 + 703) |
| | | B7 | Housing | 10:07:23 | error | UnicodeEncodeError ('ascii' codec, character ' ') | 0 | 0 |
| | | B7 | Credit G | 10:07:27 | error | same | 0 | 0 |
| | | B7 | KC1 | 10:07:31 | error | same | 0 | 0 |
| `budget100k_v1_run3` | 10:13:34 | B7 | Housing | 10:13:35 | error | AuthenticationError 401 (invalid x-api-key) | 0 | 0 |
| | | B7 | Credit G | 10:13:38 | error | same | 0 | 0 |
| | | B7 | KC1 | 10:13:42 | error | same | 0 | 0 |
| `budget100k_v1_run4` | 10:20:22 | B7 | Housing | 10:20:22 | budget_exhausted | the remaining allowance could not fit the next prompt plus its output | 17 | 91,169 |
| | | B7 | Credit G | 10:33:44 | budget_exhausted | same | 18 | 98,014 |
| | | B7 | KC1 | 10:37:31 | error, reported as scored, with an upstream SELA error after selection | IndexError: list index out of range, after 2 finished simulations (see Known bugs) | 18 | 85,389 |

Totals: `budget100k_v1` 0; `budget100k_v1_run2` 475,100; `budget100k_v1_run3` 0; `budget100k_v1_run4` 274,572. All four folders: 749,672 tokens. Every zero-token failure happened before any charged call. As agreed, no new amendment version was written for them.

Scorer admission:
- `reports/budget100k_test_v1_b5b6` scored the six B5/B6 cells of `budget100k_v1_run2`. It did not score the B7 cells of that folder because `tokens.jsonl` was missing.
- `reports/budget100k_test_v1_b7` scored the three B7 cells of `budget100k_v1_run4`. All admission checks passed for all three, including KC1, whose run status is `error`.

B7 KC1 (`budget100k_v1_run4`) is reported as **scored, with an upstream SELA error after selection**. It is not rerun and SELA is not patched. The node was recorded before the crash, and no tokens were charged after it; see Known bugs.

## (b) B7 Housing: search-time and replay dev scores

Sources: `best_validation_metric` in `result.json` (search time); `metrics.validation` in `reports/budget100k_test_v1_b7/results.json` (replay).

| | Dev RMSE |
|---|---|
| Search time, node 0 | 0.42994558594330573 |
| Replay by the scorer | 0.4299455859433058 |

The replay matches the search numerically: the largest absolute difference between the 4,128 dev predictions is 8.9e-16. The flag `dev_replay_matches_search` is `false` only because the scorer compares the predictions as text, and 287 of the 4,128 values differ as text. At 50k the same cell also showed `false` (0.4286384545737068 at both search and replay).

## (c) B5 and B6: 50k compared with 100k

Sources:
- 50k: `reports/feedback_heuristic_test_v1/results.json`, `reports/zebra_test_v1/results.json` and the `attempts.json` of each run.
- 100k: `runs/budget100k_v1_run2`.

Definitions used in the table:
- "Aborted" means attempts with status `allowance_exhausted`.
- "Tokens used" means total charged tokens, B6 controller included.
- "Unused" means (budget − tokens used) / budget.

| Baseline | Dataset | Budget | Completed / aborted | Tokens used | Tokens in aborted attempts | Unused | num_drafts |
|---|---|---|---|---|---|---|---|
| B5 | Housing | 50k | 3 / 7 | 48,253 | 29,473 (61.1%) | 3.5% | 5 |
| B5 | Housing | 100k | 10 / 0 | 79,857 | 0 | 20.1% | 5 |
| B5 | Credit G | 50k | 3 / 7 | 48,314 | 28,963 (59.9%) | 3.4% | 5 |
| B5 | Credit G | 100k | 10 / 0 | 73,522 | 0 | 26.5% | 5 |
| B5 | KC1 | 50k | 3 / 7 | 47,933 | 27,142 (56.6%) | 4.1% | 5 |
| B5 | KC1 | 100k | 10 / 0 | 75,416 | 0 | 24.6% | 5 |
| B6 | Housing | 50k | 6 / 4 | 45,397 | 0 | 9.2% | 4 |
| B6 | Housing | 100k | 10 / 0 | 91,737 | 0 | 8.3% | 8 |
| B6 | Credit G | 50k | 7 / 3 | 46,937 | 0 | 6.1% | 5 |
| B6 | Credit G | 100k | 10 / 0 | 77,265 | 0 | 22.7% | 9 |
| B6 | KC1 | 50k | 7 / 3 | 47,966 | 0 | 4.1% | 5 |
| B6 | KC1 | 100k | 10 / 0 | 77,303 | 0 | 22.7% | 9 |

What the table shows:
- At 100k every B5 and B6 cell stopped at the 10-attempt cap (`iteration_limit`), not at the budget, and no attempt was aborted.
- B6's controller prompt still used a step-cost estimate of 6,500 (`step_cost_tokens` in `zebra_summary.json`).

## (d) B7 SELA simulations at 50k and 100k

Sources:
- 50k: `reports/sela_test_v2/results.json`.
- 100k: `reports/budget100k_test_v1_b7/results.json`.

| Dataset | 50k: simulations / tokens / API calls / status | 100k: simulations / tokens / API calls / status |
|---|---|---|
| Housing | 1 / 48,787 / 15 / budget_exhausted | 1 / 91,169 / 17 / budget_exhausted |
| Credit G | 1 / 47,900 / 15 / budget_exhausted | 1 / 98,014 / 18 / budget_exhausted |
| KC1 | 1 / 44,622 / 15 / budget_exhausted | 2 / 85,389 / 18 / error (IndexError, see Known bugs) |

Tokens per simulation at 100k come from `finished_nodes.json`:
- KC1: node 0 at 41,930 tokens; node 0-3 at 85,389 tokens, so 43,459 tokens for the second simulation.
- Housing and Credit G each finished one simulation. Their remaining budget was spent on a second simulation that did not finish.

## Known bugs

1. **Upstream SELA IndexError (B7 KC1, `budget100k_v1_run4`).**
   - At 10:40:38, `finished_nodes.json` recorded node 0-3 (depth 1, dev accuracy 0.8673) before the crash. Its `tokens_after` is 85,389, which equals the last row of `tokens.jsonl`, so no tokens were charged after it.
   - The worker log then shows `Start the next rollout 1` and `Selected node id: 0-3`.
   - The IndexError comes from SELA's `metagpt/ext/sela/experimenter.py` line 74, `self.planner.plan.tasks[self.start_task_id]`. It is reached through `tree_search.py` `expand` (line 227) ← `expand_and_simulate` ← `search`.
   - The cause: the saved role of node 0-3 has `start_task_id = 3`, but the plan holds only 3 tasks (indices 0 to 2). The node is not marked terminal because `is_terminal()` uses `max_depth = 4`. So a 3-task plan with max_depth 4 sends expansion past the end of the task list.
   - The adapter selected node 0-3 after the crash, from the finished-node list.
   - The Housing and Credit G roots also have 3-task plans (`start_task_id = 2`). Both ran out of budget before any depth-1 node was expanded.
2. **Adapter error records.** `sela_baseline/run.py` stores only the exception's type and message, not the full traceback. Item 1 is therefore reconstructed from the run's files and the pinned SELA source, not from a saved traceback.
3. **MetaGPT checkout.** The pinned checkout (`~/sela/MetaGPT`, HEAD b710365) shows `metagpt/ext/android_assistant/roles/android_assistant.py` as deleted. Neither `sela_baseline/setup_sela.sh` nor `sela_baseline/overrides.txt` deletes it, and no SELA module references it. The deletion was not made by our setup, and its cause is unknown.

## Limitations

- n = 1 per cell.
- KC1 has train/test pattern overlap (majority-class reference 84.60%).
- B5 and B6 were designed after the pilot results, and this experiment was designed after the 50k results.
- SELA settings differ from its paper.
- At 100k, B5 and B6 hit the attempt cap, so their budget was not the binding constraint.
