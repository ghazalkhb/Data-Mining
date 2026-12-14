# Amendment: gated adaptive allocator (gated feedback heuristic, fixed B5) — v2

Date written: December 12, 2026. Replaces v1 (December 11), which was never run; the only change from v1 is the outcome labels in rule step 1, which now follow `amendment_three_state_feedback_v1`. Status: **frozen before any live run of this policy.** This is a named amendment to `protocols/midterm_v1/` that adds one new allocation policy, the group's own method for the final report: an improvement of the feedback heuristic (B5, `amendment_feedback_heuristic_v1`). It does not change any file fingerprinted by `midterm_v1` or by the B5 amendment; the B5 code is imported, not edited.

## Why

The token audit of B5 (`feedback_heuristic_v1` run logs) showed three problems:

1. B5 released 3,100–5,000 tokens per attempt while one complete AIDE step (code call + review call) cost 5,159–7,491 tokens, so 57–61% of each run's tokens were spent in attempts that stopped before producing a scored node.
2. Its stall rule counted those budget-caused stops as search misses (on Credit G, six stopped attempts in a row), which shrank later releases further, even though 14 of the 20 stopped attempts had already run their program and printed a validation score (on Credit G the best score of the run, 0.800, was in a stopped attempt).
3. Step cost grows with history (5,159 → 7,344 tokens within one California Housing run), so a fixed per-attempt release falls further behind as the run goes on.

This policy keeps B5's feedback rule and adds three fixes, with no extra LLM call: a gate (never release less than an estimated full step), a dynamic step-cost estimate from the same run, and three outcomes instead of two, so that budget aborts are kept apart from search failures and a stopped attempt that already printed a better validation score counts as an improvement. The adaptive explore/refine rule discussed for the full method is **not** part of this version.

## What is unchanged

Everything in `midterm_v1` that controls comparability: the original Track A splits (verified byte-identical by SHA-256), Claude `claude-sonnet-5-5`, 10 attempts, 4,096 output tokens per call, 300 s execution timeout, AIDE search defaults (5 drafts, debug probability 0.5, maximum debug depth 3), the pinned AIDE snapshot, the shared runner and backend, token accounting (input plus output, including cached input and every retry), best-node selection, metrics and failure rules. The 50,000-token runs use `protocols/midterm_v1/agent_config.json` exactly.

**One documented difference for the second budget:** the 100,000-token runs use the same frozen config with only `total_tokens` set to 100,000 (`config_for(100000)` in `baselines/gated_feedback/__main__.py`; a test asserts that no other key differs). They must be compared only with baselines run at 100,000 tokens under the same settings.

## The rule

At the start of attempt *i* (0-based, *N* = 10 attempts, total budget *B*), using only the runner's own logs (`attempts.json`, `journal.json`; validation metrics only):

1. **Labels (three outcomes, fix 3; imported unchanged from `amendment_three_state_feedback_v1`).** Each earlier attempt is
   - **improved** / **missed**: completed, exactly as in B5 (a buggy node is a miss); any other non-budget stop is also a miss;
   - **absorbed_improved**: stopped by its allowance (runner status `allowance_exhausted`) after its program ran without an exception and printed a validation score for the task metric that beats the best validation score seen so far; it counts as an improvement;
   - **absorbed**: stopped by its allowance after spending tokens, with no usable printed score or none better than the best; not counted;
   - **skipped**: stopped by its allowance with zero tokens spent; not counted.
   The parsing rule and its limits are stated in `amendment_three_state_feedback_v1`. B5 counted every budget abort as a miss.
2. **Feedback rule (unchanged from B5).** Unreleased tokens *U* = *B* − previous ceiling; fair share *F* = *U* / (*N* − *i*). Multiplier: previous counted attempt improved (completed or absorbed) → 1.5; previous two counted attempts both missed → 0.75; otherwise 1.0. Base ceiling = previous ceiling + ⌊multiplier × *F*⌋, capped at *B*.
3. **Step cost (fix 2).** *C* = the larger of the mean and the most recent token cost of the completed attempts of this run (rounded up). Before any attempt has completed, *C* = 6,500.
4. **Gate (fix 1).** *E* = ⌈*C* × 1.3^(1 + *k*)⌉, where *k* is the number of budget aborts (absorbed attempts, with or without a score) since the last completed attempt. Ceiling = max(base ceiling, tokens used so far + *E*), capped at *B*, so the attempt can spend at least *E* tokens.
5. **Tail.** If *B* − ceiling < *E* (what would stay unreleased cannot fund another estimated step), release everything now. The last attempt always releases everything.

Ceilings are cumulative: released but unused tokens carry forward, future tokens are never borrowed, and the final unused balance expires, as in B2, B3 and B5. Every decision (labels, multiplier, *C*, *E*, base ceiling, final ceiling and which rule set it) is written to `gated_decisions.json` in the run folder.

## Constants and disclosures

- **6,500** (initial step cost): the same value disclosed in `amendment_zebra_v1`, the midpoint of the completed-step costs in the B5 v1 logs.
- **Mean or latest, whichever is larger:** step cost grows with history, so the mean of earlier steps alone lags behind the next step.
- **Margin 1.3:** in the B5 v1 logs the ratio of a completed step's cost to the previous completed step's cost was at most 1.27 (California Housing 1.22 and 1.17, Credit G 1.02 and 1.00, KC1 1.27 and 1.01). Over-releasing wastes nothing in this runner, because unused tokens carry forward; under-releasing causes an abort, so the margin errs upward.
- **Raise by 1.3 again after each budget abort:** an abort shows the estimate was too low; without this, the same estimate would cause the same abort again (observed in an offline test before this amendment was frozen).
- **Disclosure:** this rule was designed after seeing the `midterm_v1` pilot results, the B5, ZEBRA and SELA test results, and the B5 token logs. The constants come from process data (token costs), not from test scores, and were not tuned with development runs: no paid run of this policy was made before this amendment was frozen. Offline tests used a scripted fake model only. Offline (Credit G, 50,000 tokens, fake programs that print the score the review reports): B5 completed 4 steps, the three-state rule alone 5, this allocator 7; with one unparsable code reply, 1, 4 and 7. At 100,000 tokens the three-state rule alone and this allocator both completed 10 steps in the offline test, because no attempt was absorbed and the gate never binds.

## Implementation

- `baselines/gated_feedback/policy.py`: the rule, through the same `ceiling(iteration, total, iterations)` interface; it imports the labels and multiplier from `baselines/three_state_feedback/policy.py` and reads only runner logs.
- `baselines/gated_feedback/__main__.py`: `check` (no model calls) verifies this amendment's hashes and the original splits against `midterm_v1`; `run` / `run-all` take `--budget 50000` or `--budget 100000`, run seed 42 only, refuse to reuse an output folder and never restart a failed cell.
- `baselines/tests/test_gated_feedback.py` and `baselines/tests/test_three_state_feedback.py`: offline tests with a scripted Anthropic fake that returns thinking blocks before text, an unparsable code reply (AIDE retry path), growing prompt costs and allowance-cut replies, run through the real pinned AIDE agent on the real splits at both budgets. They check: within budget, ledger reconciles, a solution is selected, the test split never reaches the agent, budget aborts only where the gate could not be met, and fewer aborted tokens than B5 on the same fake model.
- `scripts/evaluate_final_methods_test.py --policy gated_feedback`: independent test scoring that reuses the frozen `scripts/evaluate_original_test_splits.py` functions and admits only runs that pass the checks (frozen config or the documented 100,000-token difference, budget, exact usage, ledger reconciliation, split manifest).
- `scripts/analyse_token_ledgers.py`: token audit from run logs (completed vs aborted attempts, aborted attempts with a printed score, waste, step cost, stages reached, which rule set each ceiling). It reproduces the B5 v1 waste figures (61%, 60%, 57%).

## Evaluation plan

Six evaluation runs: California Housing, Credit G and KC1 (original Track A splits), seed 42, one run each, at 50,000 and at 100,000 tokens; n = 1 per cell. Expected spend at most 450,000 tokens. The three-state rule alone (`amendment_three_state_feedback_v1`) is run separately as the ablation. Independent test scoring, reporting and failure handling follow `midterm_v1` exactly. Report this policy as a new row labelled as added by this amendment on the date above.

Primary measures are from the token audit: completed steps, tokens in aborted attempts (waste), and the stages AIDE reached. The expectation that the 50,000-token results move closer to the 100,000-token results is a **hypothesis**, not a claim; with n = 1, score differences are a few test rows and support no ranking or significance.

## Commands

```sh
uv run python -m baselines.gated_feedback check
export ANTHROPIC_API_KEY="<your key>"   # shell only; never in a file
caffeinate -i uv run python -m baselines.gated_feedback run-all --budget 50000 --run-root runs/gated_feedback_50k_v2
caffeinate -i uv run python -m baselines.gated_feedback run-all --budget 100000 --run-root runs/gated_feedback_100k_v2
uv run python scripts/evaluate_final_methods_test.py --policy gated_feedback --budget 50000 --runs runs/gated_feedback_50k_v2 --output runs/gated_feedback_50k_test_v2 --report reports/gated_feedback_50k_test_v2
uv run python scripts/evaluate_final_methods_test.py --policy gated_feedback --budget 100000 --runs runs/gated_feedback_100k_v2 --output runs/gated_feedback_100k_test_v2 --report reports/gated_feedback_100k_test_v2
uv run python scripts/analyse_token_ledgers.py --runs runs/gated_feedback_50k_v2 --output reports/gated_feedback_50k_test_v2/token_audit.md
uv run python scripts/analyse_token_ledgers.py --runs runs/gated_feedback_100k_v2 --output reports/gated_feedback_100k_test_v2/token_audit.md
```

`checksums.json` in this folder fingerprints this amendment and its implementation.
