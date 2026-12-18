# Amendment: three-state feedback heuristic (B5 with absorbed attempts kept apart) — v1

Date written: December 12, 2026. Status: **frozen before any live run of this policy.** This is a named amendment to `protocols/midterm_v1/` that adds one allocation policy: the feedback heuristic (B5, `amendment_feedback_heuristic_v1`) with one change to how attempt outcomes are labelled. It is the single-rule variant of the gated adaptive allocator (`amendment_gated_feedback_v2`) and serves as its ablation. It does not change any file fingerprinted by `midterm_v1` or by the B5 amendment; the B5 code is imported, not edited.

## Why

B5 labels an attempt that spent tokens as improved or missed. An attempt stopped by its allowance (runner status `allowance_exhausted`, called *absorbed* here) is always a miss. In the B5 v1 logs at 50,000 tokens, 20 attempts were absorbed after spending tokens, and 14 of them had already run their program without an exception and printed a validation score (California Housing 7 of 7, Credit G 4 of 7, KC1 3 of 6). On Credit G the highest validation score printed in the whole run, 0.800, came from an absorbed attempt; the best completed step reached 0.785. B5 counted it as a miss.

## What is unchanged

Everything in `midterm_v1` that controls comparability, exactly as listed in `amendment_gated_feedback_v2` (splits, model, attempts, output limit, timeout, AIDE defaults and snapshot, runner, backend, token accounting, best-node selection, metrics, failure rules). The release rule is B5's. The 100,000-token runs use the frozen config with only `total_tokens` set to 100,000 (`config_for(100000)`; a test asserts no other key differs).

## The rule

At the start of attempt *i*, using only `attempts.json` and `journal.json`:

1. **Three outcomes.**
   - **Completed attempt:** improved or missed, exactly as in B5 (non-buggy journal node whose validation metric beats the best so far → improved).
   - **Absorbed attempt with a result:** the partial execution saved by the runner has no exception and its output contains a line starting with "Validation" that names the task metric (RMSE, or accuracy / acc) followed by ":" or "=" and a number (accuracy must lie in [0, 1], RMSE must be ≥ 0; the last such line counts). If that score beats the best validation score seen so far (completed or absorbed, direction from the task manifest), the attempt is **absorbed_improved** and counts as an improvement. Otherwise it is **absorbed** and is not counted.
   - **Absorbed attempt without a usable result** (code call cut off, exception, or no matching line): **absorbed**, not counted.
   - An attempt that spent zero tokens stays **skipped**, as in B5.
2. **Release rule (unchanged from B5).** Fair share *F* = (*B* − previous ceiling) / (*N* − *i*). Multiplier: previous counted attempt improved (completed or absorbed) → 1.5; previous two counted attempts both missed → 0.75; otherwise 1.0. The last attempt releases everything. Ceilings are cumulative.

Every decision (labels, the printed scores read from absorbed attempts, multiplier, release) is written to `three_state_decisions.json` in the run folder.

## Disclosures

- The printed score is the program's own output. The review call that would have checked it for bugs and extracted the metric was cut off, so the score is less reliable than a journal metric. It only sets the multiplier: it never enters the journal and cannot become the selected solution (the unchanged runner drops aborted nodes).
- Because absorbed scores count toward "best so far", a later completed step must beat them to count as improved.
- Relabelling the B5 v1 logs with this rule (labels only; the budget path would differ) gives 5 absorbed_improved attempts (California Housing 2, Credit G 2, KC1 1), including the Credit G 0.800 attempt.
- Offline test only (scripted fake model whose programs print the score the review reports, Credit G, 50,000 tokens): B5 completed 4 steps, this rule 5; with one unparsable code reply, 1 versus 4. At 100,000 tokens no attempt was absorbed, so the rule had nothing to act on.
- **Disclosure:** the rule was proposed by the group after seeing the B5 token logs and the `midterm_v1`, B5, ZEBRA and SELA results. No paid run of this policy was made before this amendment was frozen.

## Implementation

- `baselines/three_state_feedback/policy.py`: `partial_metric`, `outcomes`, `multiplier` and the policy class; imports B5's constants.
- `baselines/three_state_feedback/__main__.py`: `check` (no model calls; verifies this amendment's hashes and the splits), `run` / `run-all` with `--budget 50000|100000`, seed 42, never reuses an output folder.
- `baselines/tests/test_three_state_feedback.py`: offline tests (score parsing, three states on the B5 Credit G pattern, lower-is-better, release rule, real pinned AIDE run at both budgets).
- `scripts/evaluate_final_methods_test.py --policy three_state_feedback`: independent test scoring with the frozen evaluator functions.
- `scripts/analyse_token_ledgers.py`: token audit, now also counting absorbed attempts with a printed score.

## Evaluation plan

Three evaluation runs at 50,000 tokens (California Housing, Credit G, KC1; seed 42; n = 1 per cell), at most 150,000 tokens. Optional: the same three at 100,000 tokens. Report next to B5 and the gated adaptive allocator; with n = 1 no ranking or significance claims.

## Commands

```sh
uv run python -m baselines.three_state_feedback check
export ANTHROPIC_API_KEY="<your key>"   # shell only; never in a file
caffeinate -i uv run python -m baselines.three_state_feedback run-all --budget 50000 --run-root runs/three_state_feedback_50k_v1
uv run python scripts/evaluate_final_methods_test.py --policy three_state_feedback --budget 50000 --runs runs/three_state_feedback_50k_v1 --output runs/three_state_feedback_50k_test_v1 --report reports/three_state_feedback_50k_test_v1
uv run python scripts/analyse_token_ledgers.py --runs runs/three_state_feedback_50k_v1 --output reports/three_state_feedback_50k_test_v1/token_audit.md
```

`checksums.json` in this folder fingerprints this amendment and its implementation.
