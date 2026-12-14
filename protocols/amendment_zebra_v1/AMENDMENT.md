# Amendment: ZEBRA adapted to AIDE — v1

Date written: November 1, 2026. Status: **frozen before any live run of this policy.** A named amendment to `protocols/midterm_v1/` adding one allocation method. No file fingerprinted by `midterm_v1` is changed.

Source method: May Hamri and Inbal Talgam-Cohen, *ZEBRA: Zero-shot Budgeted Resource Allocation for LLM Orchestration*, arXiv:2605.20485 (2026). No official code was found; this is an implementation from the paper's equations.

## What ZEBRA does (paper)

A prompted controller LLM estimates, for each workflow phase *i*, a quality ceiling *a_i* and two operating points (tokens to reach about 50% and 90% of the phase's potential). These define a saturating curve g_i(x) = 1 − a_i·e^(−b_i·x) with b_i = √((ln 2 / tokens_basic)·(ln 10 / tokens_great)). The budget is split once, before execution, by maximising ∏ g_i (the paper's best "mult_offset" objective) with water-filling on the Lagrange multiplier. The controller's cost counts against the budget.

## Mapping to this project (documented choices)

| ZEBRA concept | Here |
| --- | --- |
| Workflow phases | AIDE's two real stages: **explore** (drafts written from scratch) and **refine** (improve the best node or debug a buggy one) |
| Controller model | `claude-sonnet-5-5`, same as the agent; one call per run, at most 1,024 output tokens |
| Budget unit | Tokens (all phases use one model, so the paper's USD conversion is a constant factor) |
| Budget | 50,000 tokens per run, **including** the controller call; the agent receives 50,000 − controller tokens |
| How the split acts on the agent | Number of AIDE drafts = round(explore tokens / 6,500), clamped to 1–10; the agent's ceiling is one pool, as ZEBRA allocates per phase, not per step |
| Allocation timing | Once, before execution (as in the paper) |

**The one deviation from the other baselines:** AIDE's `num_drafts` (default 5) is set by ZEBRA's split. Without this, the split cannot change AIDE's behaviour: in the feedback-heuristic runs every completed node was a draft, so AIDE never reached refinement under the default. Everything else is the frozen `midterm_v1` configuration (model, 50,000-token budget, 10 attempts, 4,096-token output cap, 300 s timeout, debug probability 0.5, maximum debug depth 3, pinned AIDE, shared runner and accounting, splits, metrics, seed 42, failure rules).

**Step cost of 6,500 tokens.** Given to the controller and used to convert explore tokens into a draft count. It is the midpoint of the observed cost of one completed AIDE step (5,159–7,491 tokens) in the `feedback_heuristic` v1 runs (`reports/feedback_heuristic_test_v1/token_waste_analysis.md`). This is process information from earlier runs on the same datasets (no test scores were used); it is disclosed here because it was chosen after those runs.

**Predeclared fallback.** If the controller reply cannot be parsed into valid curves, both phases receive identical curves (an even split) and the run continues; the fallback is recorded and reported. A failed controller call is a failed cell. Nothing is retried.

## Implementation and tests

- `baselines/zebra/allocation.py` — curves and mult_offset water-filling.
- `baselines/zebra/controller.py` — the counted controller call, parsing, fallback, draft count.
- `baselines/zebra/policy.py` — one-pool ceiling of 50,000 − controller tokens.
- `baselines/zebra/__main__.py` — `check` (no model calls; verifies these hashes and the `midterm_v1` splits) and `run-all` (seed 42, refuses to reuse a folder, never restarts a cell).
- `baselines/tests/test_zebra.py` — offline tests with a scripted Anthropic-shaped client, including complete runs through the pinned AIDE agent with the frozen config and the fallback path.

Artifacts per cell: the usual runner files in `…/zebra/seed42/` plus `…/zebra/seed42_zebra/` with `controller_tokens.jsonl` and `zebra_summary.json` (curves, controller reply, split, draft count, total charged tokens).

## Evaluation and reporting

Three runs (California Housing, Credit G, KC1; original Track A splits; seed 42; n = 1). Expected spend at most 150,000 tokens. Test scoring uses the unchanged `midterm_v1` evaluator functions. Report the controller tokens, the split and the draft count next to the scores, and label the column as added by this amendment. If ZEBRA chooses 5 drafts, it differs from capped AIDE only by its controller overhead; report that plainly.

## Commands

```sh
uv run python -m baselines.zebra check
export ANTHROPIC_API_KEY="<new key>"   # shell only
caffeinate -i uv run python -m baselines.zebra run-all --run-root runs/zebra_v1
```
