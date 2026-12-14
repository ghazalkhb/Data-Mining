# Frozen experimental protocol — midterm v1

Freeze date: October 29, 2026. Status: **post-pilot protocol freeze for subsequent work**. The original pilot scores, code audits, KC1 data audit, and grouped sensitivity scores were already available when this version was written. This is not a preregistration of those experiments. `protocol.json` is the machine-readable specification; `checksums.json` records SHA-256 fingerprints of the frozen inputs and implementation.

## Scope and separate tracks

**Track A: original agent pilot and direct reproduction.** California Housing, Credit G, and KC1 use their existing original `prepared_data/<task>/` splits. These are the exact splits used by the saved 12 evaluation runs. Preserve the original KC1 row split for direct reproduction and disclose its duplicate-pattern problem. Changing KC1 to grouped splits in a new full agent comparison requires a new protocol version; results must not be pooled with the original pilot.

**Track B: frozen-program grouped KC1 sensitivity.** Use the existing `prepared_data/kc1_grouped_sensitivity/` partition and the four byte-identical source copies in `runs/kc1_grouped_sensitivity/sources/`. This evaluates the previously selected programs after local retraining. The allocation policies and agent search are not executed. There is no LLM budget or LLM cost in this track. The earlier program selection used some rows now assigned to grouped test, so this is supporting sensitivity evidence rather than a completely fresh evaluation of agent methods.

The existing scripts/results are frozen as observed, including documented limitations. Fixes to selected programs, a new allocator, or changes to the agent implementation require an explicitly named amendment/variant with hashes before its evaluation. A new implementation may be compared only under the same controls, with its addition documented prospectively.

## Data and partitions

- Raw inputs: `Data/california_housing.csv`, `Data/dataset_31_credit-g.arff`, `Data/kc1.arff`.
- Track A: preserve the saved row-index manifests, CSV bytes, target columns, stratified classification splits, and split seed 42. Train/validation/test sizes are Housing 12,384/4,128/4,128; Credit G 600/200/200; KC1 1,265/422/422. Do not resplit, deduplicate, relabel, or change cohort membership within this version.
- Track B: preserve 1,264/423/422 rows. Full exact equality of all 21 predictors defines the grouping, excluding the label. Use the already saved five-fold StratifiedGroupKFold partition (shuffle=True, random_state=42): folds 2–4 train, fold 1 validation, fold 0 test. No alternative seed/fold is selected by model performance. All 20 conflicting-label groups stay intact in one split; all rows are retained. Pairwise group overlap must remain zero.
- Frozen manifests and split files are referenced by SHA-256, not merely by a seed. File or assignment drift invalidates conformance.
- KC1 original validation/test have approximately 49%/50% training-feature overlap. Primary pilot numbers remain preliminary; the grouped track supplies a separately labeled sensitivity check.

## Metrics and selection

| Dataset | Target | Primary metric | Direction |
| --- | --- | --- | --- |
| California Housing | MedHouseVal | RMSE in original target units ($100,000) | Minimize |
| Credit G | class | Accuracy on predicted labels | Maximize |
| KC1, both tracks | defects | Accuracy on predicted labels | Maximize |

Retain these primary metrics for comparability; do not promote a favorable secondary metric after seeing a result. For classification, additionally report balanced accuracy, positive-class precision/recall/F1, confusion matrices, and a training-majority reference. Positive means `bad` for Credit G and `True` (defective) for KC1. For grouped KC1, additionally report feature-group-weighted accuracy, assigning total weight one to each pattern within the scored split.

Use the best completed, nonbuggy, scored journal node by validation metric; do not substitute an unscored partial proposal. Preserve the pinned upstream tie behavior. Independently compute the final metric with an evaluator, rather than treating LLM feedback extraction as independent scoring. Use feature-only inputs to `predict(X)`; the evaluator holds labels. Report validation and test in separate columns.

The solution may fit preprocessing and model parameters only on training data. Validation may guide the agent's search and solution selection. After a solution is frozen, score it once on the reserved test split; do not tune, choose among programs, retry for a better score, or refit on train plus validation in this version. Test performance remains unmeasured for the original saved pilot programs at this freeze. The test labels have been inspected for data quality, and the grouped sensitivity experiment has used the same source dataset, so claims of a completely untouched dataset are inappropriate.

## Agent, budgets, and stopping

- Provider/model: Anthropic `claude-sonnet-5-5` for generation and feedback. Provider default sampling settings; no remote sampling seed is available in the runner. The model ID is frozen; it is not a guarantee that the provider will never update its serving behavior.
- Shared total allowance: **50,000 input plus output tokens per logical agent run**, including code generation, feedback, extraction retries, tool schema, and budget-prompt text. Cached inputs count at full token count. Do not label unused tokens as spent.
- At most **10 experiment attempts**, including incomplete attempts; this limit applies to all four policies. Distinguish attempted iterations from completed/scored iterations in reports.
- At most 4,096 generated tokens per call; the remaining allowance may reduce this ceiling. Code execution timeout 300 seconds; provider request timeout 120 seconds. SDK automatic retries: zero.
- Retain AIDE's pinned search defaults: five drafts, debug probability 0.5, maximum debug depth three. Freeze the vendored commit, local transport/prompt/stopping changes, dependency lock, and implementation hashes.
- Equal allocation releases 5,000 tokens per attempt. Unused allowance carries forward; future allowances cannot be borrowed. Remaining allowance expires after attempt 10.
- Fixed schedules use largest-remainder integer apportionment and the same forward-carry rule. The exact implementation is fingerprinted.
- AIDE capped and budget-aware prompting have the global balance available at each attempt and terminate when the next request cannot fit, the LLM explicitly stops where supported, or attempt 10 finishes. The budget-aware condition supplies remaining budget to both generation and feedback while retaining upstream node selection.
- Count generation/feedback before validating response content. Truncated or malformed replies consume their actual recorded usage. A proposal without completed feedback cannot enter the scored journal. A failed/partial attempt's consumed tokens remain charged.

## Candidate schedules and development evidence

Candidate set is frozen to exactly:

1. Uniform: `[1,1,1,1,1,1,1,1,1,1]`.
2. Front loaded: `[4,4,3,3,2,2,1,1,1,1]`.
3. Refinement reserved: `[1,1,1,1,2,2,3,3,4,4]`.

Retain the existing leave-one-dataset-out development selections for Track A. Each selection used the other two original datasets, the same three candidates, and development seeds 42, 43, 44: 18 valid runs per target, 54 total. Rank candidates within each dataset/seed, average ranks across units, and use lexical JSON weight order to break equal mean ranks. Missing valid solutions share worst rank. Reject unbalanced, duplicated, unknown-usage, or over-budget development evidence. There is no new development tuning authorized by this freeze.

All three existing selections chose the front-loaded weights. The artifact and all development-result evidence hashes are frozen. Reuse them for direct pilot reproduction; do not reselect schedules using target validation/test scores. Call this the best of three tested development schedules, not a universally optimal schedule. Any change to development datasets, splits, candidate set, tuning seeds, or selection rules requires a new version.

## Runs and reporting

Evaluation seed: **42 only**. The budget-constrained pilot has n=1 per method/dataset. The grouped track also uses model seed 42 and one partition. Three/five evaluation seeds are not imposed by this protocol. Development seeds are not evaluation repetitions. Report individual results descriptively; do not claim run-to-run stability, statistical significance, or general superiority from this pilot.

Always show primary metrics, actual tokens, exactness/unknown-usage flags, attempted and completed/scored iterations, errors, valid-solution availability, and development/retry costs separately. Include all predeclared cells and failed attempts. Do not pick a seed, output directory, code repair, model, or metric based on favorable test performance. CPU time is separate from the token cap, so equal caps do not establish equal runtime.

## Prospective failure rules

| Event | Frozen handling for subsequent operations |
| --- | --- |
| Normal budget stop or iteration limit | Retain the best completed scored solution if available; report the stopping reason and unused balance. |
| Generated-code exception/timeout recognized by AIDE | Allow normal upstream feedback/debugging within the same 10 attempts and 50k budget. Buggy or incomplete nodes cannot be the final valid solution. |
| No valid scored solution | Report a failed cell with metric N/A; preserve logs and costs. Never replace the metric with zero or silently omit the cell. |
| API/preflight/transport/runner error | Stop the affected run; preserve its artifacts and report the failure. No automatic fresh-budget whole-run restart and no success-only replacement. |
| Lost response or missing provider usage | Keep the conservative reservation and unknown-usage flag. Report confirmed usage separately from that reservation; exclude the run from exact-budget scored comparisons and include it in failure accounting. |
| Provider count mismatch or overspend | Mark the run invalid for cap-conformance comparisons and preserve all evidence. |
| Split/config/code/checksum drift | Abort conformance checks before further comparison. Create a named amendment for intended changes. |
| Infrastructure recovery requiring restart | Requires a documented amendment before the restart. Keep all prior attempts/costs; no silent cap reset. The existing runner has no supported exact resume mechanism, so the default is to stop the failed cell. |

Historical pilot retries occurred before these prospective rules were frozen. Preserve and disclose them as historical recovery attempts; do not claim they followed a rule written later. Existing failed/partial artifacts and the unknown-usage development call remain in the cost record. This freeze does not turn those attempts into preregistered clean repetitions.

## Conformance and amendments

Run `uv run python scripts/freeze_experiment_protocol.py verify` before subsequent work. This validates hashes, snapshots, partitions, and frozen configuration without API calls. For a saved agent result, run `uv run python scripts/freeze_experiment_protocol.py check-result --result PATH/result.json`; this checks the original-pilot configuration and token-ledger conformance, not scientific validity or compliance on every possible model input. The existing generic baseline CLI is not automatically gated by this verifier.

The frozen config is `agent_config.json` in this directory. The generic baseline default config (100k/OpenAI) is outside this protocol. Do not run an unqualified default command and label it conformant. Use the copied dataset-specific schedule for fixed-schedule reproduction. No experiment or paid call is launched by the freezing/verification tools.

Content hashes make accidental drift detectable; they are not an external timestamp, immutable storage service, or cryptographic signature from another party. Preserve this version. Intended changes require a new version with the reason, date, exact changes, and disclosure of which outcomes were already observed.
