# Amendment: simple feedback heuristic — v1

Date written: November 1, 2026. Status: **frozen before any live run of this policy.** This is a named amendment to `protocols/midterm_v1/` that adds one new allocation policy, as `midterm_v1` requires for "code fixes or new method implementation". It does not change any file fingerprinted by `midterm_v1`; `scripts/freeze_experiment_protocol.py` hashes for the existing implementation still apply.

## Why

The baseline plan lists a simple feedback heuristic as an essential comparison: an inexpensive adaptive policy that adjusts allowances by a predetermined rule based on validation improvement, failures or stagnation. It tests whether a more elaborate adaptive allocator beats a cheap adaptive rule, not only static schedules.

## What is unchanged

Everything in `midterm_v1` that controls comparability: the original Track A splits (verified byte-identical by SHA-256), Claude `claude-sonnet-5-5`, 50,000 input-plus-output tokens per run, 10 attempts, 4,096 output tokens per call, 300 s execution timeout, AIDE search defaults (5 drafts, debug probability 0.5, maximum debug depth 3), the pinned AIDE snapshot, the shared runner and backend, token accounting, best-node selection, metrics and failure rules. The frozen config is `protocols/midterm_v1/agent_config.json`, read directly by the new command.

## The rule

At the start of attempt *i* (0-based, *N* = 10, total *B* = 50,000):

1. Unreleased tokens *U* = *B* − previous cumulative ceiling. Fair share *F* = *U* / (*N* − *i*).
2. Classify each earlier attempt from the runner's own logs (`attempts.json`, `journal.json`; validation metrics only):
   - **improved** — completed with a non-buggy node whose validation metric beats the best so far (direction from the task manifest);
   - **missed** — completed without beating the best (including buggy nodes), or aborted after spending tokens;
   - **skipped** — aborted with zero tokens spent because the allowance could not fit the prompt. Skipped attempts are ignored by the rule.
3. Multiplier from the counted attempts: previous attempt improved → **1.5**; previous two both missed → **0.75**; otherwise (no evidence, or one isolated miss) → **1.0**.
4. Release ⌊multiplier × *F*⌋, capped at *U*. The last attempt releases all of *U*. Ceilings are cumulative: unused released tokens carry forward, future tokens are never borrowed, and the final unused balance expires — the same carry rule as equal allocation and the fixed schedule.

Rationale for the constants: 1.0 reproduces equal allocation when there is no signal; 1.5 spends more while AIDE's improve step is productive; 0.75 saves tokens during stagnation without starving the next attempt (0.75 × 5,000 = 3,750 tokens can still fit a typical prompt plus a short reply). The constants were **chosen by reasoning, not tuned**: no development runs were made, so the policy has zero development cost. Disclosure: the author had seen the `midterm_v1` pilot results when writing this rule.

Every decision is written to `heuristic_decisions.json` in the run folder.

## Implementation

- `baselines/feedback_heuristic/policy.py` — the rule. It uses the same `ceiling(iteration, total, iterations)` interface as the other policies and reads only the logs the shared runner writes after each attempt, so the fingerprinted runner is unchanged.
- `baselines/feedback_heuristic/__main__.py` — `check` (no model calls) verifies this amendment's hashes and the original splits against `midterm_v1`; `run` / `run-all` run seed 42 only, refuse to reuse an output folder, and never restart a failed cell.
- `baselines/tests/test_feedback_heuristic.py` — offline tests (scripted fake model; no key, no cost), including a run through the real pinned AIDE agent.

## Evaluation plan

Three evaluation runs: California Housing, Credit G, KC1 (original Track A splits), seed 42, one run each, n = 1. Expected spend at most 150,000 tokens. Independent test scoring, reporting and failure handling follow `midterm_v1` exactly. Report this policy as a fifth column next to the four `midterm_v1` results, labelled as added by this amendment on the date above; do not claim significance or a ranking from n = 1.

## Commands

```sh
uv run python -m baselines.feedback_heuristic check
export ANTHROPIC_API_KEY="<your key>"   # shell only; never in a file
uv run python -m baselines.feedback_heuristic run-all --run-root runs/feedback_heuristic_v1
```

`checksums.json` in this folder fingerprints this amendment and its implementation.
