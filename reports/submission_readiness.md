# Midterm submission readiness audit

Accounting/reproduction follow-up: the [October 30 audit](accounting_reproducibility_v1/report.md) reconciles all saved result totals and available per-attempt caps, archives eight failed/partial directories, distinguishes main-experiment from diagnostic costs, and documents three project-wide unknown-usage calls plus orphan metadata. Historical recovery aggregates exceed one 50k budget for two development cells. A fresh venv/cache installation reproduces the original split bytes and all 12 programs' validation/test predictions. The original suite has one stale provider fixture (62 pass/1 fail); a separately corrected test-only copy gives 63 passes without editing frozen production/test files. Actual provider billing remains outside the local audit.

Descriptive reporting is now complete in the [statistical summary](statistical_summary_v1/report.md): individual final runs, means, unavailable sample SDs for n=1, all pairwise policy differences, and original/grouped KC1 balanced accuracy, defect recall, F1, and majority references. The 54 existing development runs supply 18 separate three-seed mean/SD summaries; these are not treated as repetitions of the final four-policy comparison.

Latest evaluation update: [independent original-split test scoring](original_test_evaluation_v1/report.md) is complete for all 12 validation-selected programs. The evaluator independently computed test metrics, reproduced prior validation predictions, verified source/split hashes, and used no LLM calls. This closes the held-out-scoring gap identified in the original readiness review. Single-seed uncertainty, original KC1 feature overlap, and the known code-audit caveats remain limitations.

Experimental controls are now recorded in the [post-pilot midterm v1 freeze](../protocols/midterm_v1/PROTOCOL.md): exact data and implementation hashes, separate original-agent and grouped-sensitivity tracks, original primary metrics, 50k tokens, 10 attempts, frozen candidate schedules and selected schedules, one evaluation seed, and prospective failure rules. All 12 historical evaluation results pass its configuration/accounting checks. The freeze was made after the existing outcomes; it is not a retrospective preregistration. See [verification evidence](protocol_freeze_verification.json).

Reviewed against the November 2 requirements supplied by the student. This is a readiness assessment, not the conference-format midterm report.

## Verdict

Not ready to submit as-is. The project has actual baseline executions, code, configurations, datasets, validation results, and independently scored original-split test results. It does not yet have the required ACM/IEEE manuscript or report appendix. Final evaluation remains single-seed under the budget-constrained frozen protocol; run-to-run reliability is unmeasured.

The previous statement that the experiment was complete referred to the planned single-seed run matrix, not to completion of the submission requirements.

Follow-up: the [selected-program audit](selected_solution_audit/report.md) is now complete. Twenty-four local replays reproduce all 12 validation metrics and find no observed external validation-target leakage or validation-fitted preprocessing in the selected programs. One missing-coordinate robustness failure, an internal early-stopping concern, and three dormant test-file branches are documented there. Independent original-split test scoring is now complete; repeated final agent evaluations remain unmeasured.

The [KC1 data audit](kc1_data_audit/report.md) is also complete: 208/422 validation rows and 213/422 test rows have exact feature matches in training; 20 feature patterns have conflicting labels. A grouped split is recommended for claims about unseen-pattern generalization. The overlapping validation subset is almost entirely negative, and all four selected programs predict its majority class, so overlap alone is not proof of memorization. A local frozen-program sensitivity check is possible without paid agent reruns.

That [local grouped-split sensitivity check](kc1_grouped_sensitivity/report.md) has now been completed at zero LLM cost. All four frozen KC1 programs were retrained on one predetermined feature-grouped split, with zero cross-split feature overlap and independently computed validation/test metrics. Grouped test accuracy is 85.07%–86.02%, compared with 84.60% for a training-majority reference; defect recall is 10.77%–29.23%. This supplements the original single-seed pilot, rather than constituting fresh allocation-policy search runs or fully independent evidence from a previously unused dataset. Independent test scoring of the original experiment is also complete; repeated final agent evaluations remain unmeasured.

## Requirement mapping

| Requirement | Evidence and status | Remaining work |
| --- | --- | --- |
| ACM/IEEE report, at most 5 main-text pages | No project manuscript in TeX, PDF, or Word was found. The existing report is a Markdown results table. | Write and render a conference-format manuscript; check main-text page count separately from references and appendix. |
| Problem and motivation | The implementation studies input-plus-output token limits for an iterative ML agent. | Explain the research question, resource constraint, and intended adaptive allocation method. |
| Related work and baseline justification | AIDE is vendored with a pinned commit and MIT license. | Cite AIDE and relevant agent/budget literature; distinguish external work from project-designed controls. |
| Conceptual and algorithm descriptions | Four policy implementations and an extensive README exist. | Explain AIDE search, each policy, carry-forward rules, feedback costs, truncation, stopping, and modifications in the paper. |
| Setup and repeated runs | Three datasets; 50,000-token cap; Sonnet 5.5; 10 attempts; one final evaluation seed per cell. | Report the exact setup and add repeated final evaluation seeds, or explicitly acknowledge the unmet repetition objective and preliminary status. |
| Actual results and discussion | Twelve completed evaluation cells, all with exact recorded usage and within their cap. | Present the table, discuss uncertainty and failed attempts, and distinguish validation selection from held-out evaluation. |
| Reproduction limitations | README documents some limitations; saved artifacts record failed attempts and a timeout. | Consolidate model nondeterminism, runtime, retries, validation reuse, data quality, and cost scope in the manuscript. |
| Installation/run appendix | README has useful commands, but no paper appendix exists. | Include commands matching the actual 50k Anthropic experiment and distinguish existing prepared splits from fresh preparation. |
| Baseline code and configs | Source, upstream license, dependency lock, and experiment config are available. | Package them with clean instructions and explicit provenance. |
| Datasets or links | Raw CSV/ARFF files and prepared splits exist in `Data/` and `prepared_data/`. | Include these files in the submission or provide verified shareable source links and dataset citations. |

## Current results

These are best validation scores selected during each agent run. The selected programs' saved execution output agrees with the reported metrics. This audit did not independently execute their predictions on the held-out test data.

| Baseline | California Housing RMSE (lower is better) | Credit G accuracy | KC1 accuracy |
| --- | ---: | ---: | ---: |
| AIDE with external cap | 0.42617 | 77.50% | 86.73% |
| Equal allocation | 0.44128 | 78.00% | 86.49% |
| Development-selected fixed schedule | 0.41318 | 79.50% | 85.78% |
| Budget-aware prompting | 0.40950 | 80.00% | 86.49% |

Budget-aware prompting has the lowest observed housing RMSE and highest observed Credit G accuracy. AIDE has the highest observed KC1 accuracy. Equal allocation and budget-aware prompting on KC1 should be presented as tied at the available precision: their reported values differ through rounding. AIDE's KC1 advantage is approximately one correct prediction among 422 validation examples. The Credit G advantage of budget-aware prompting over AIDE is five examples among 200.

These results do not establish statistical superiority or an advantage of a novel adaptive allocator. The four evaluated methods are AIDE and three budget-policy variants of the same agent; a separate proposed adaptive allocator was not found among the evaluated methods.

## Experimental evidence and limitations

- All twelve final evaluation cells use seed 42. The 54 valid development runs use seeds 42, 43, and 44 for schedule selection; they are not three repetitions of each final baseline comparison. Recommend two additional final evaluation seeds per cell (24 additional evaluation runs), keeping the existing frozen schedules and data split. Report variation over agent runs separately from variation over data splits.
- Train/validation/test sizes are 12,384/4,128/4,128 for California Housing, 600/200/200 for Credit G, and 1,265/422/422 for KC1. Row-index sets are disjoint. Classification splits are stratified.
- The agent selects solutions using validation feedback. Existing result JSON files contain no independent held-out test metric. Re-execute each frozen selected solution and score `predict(X_test)` with a deterministic evaluator. This can be done locally without new LLM calls. Do not use test scores to select or revise solutions.
- KC1 validation contains 357 negative and 65 positive examples. A majority-class predictor scores 84.60% accuracy. Add a majority-class reference and minority-class metrics such as recall, F1, and balanced accuracy; retain accuracy as the original selection metric.
- KC1 has 73 distinct feature patterns present in both train and validation. Disjoint row indices therefore do not guarantee distinct observations. Investigate exact duplicates and conflicting labels; disclose possible optimism. Any deduplicated or group-split experiment must be a separately identified protocol rather than silently replacing the existing splits/results.
- Equal allocation completes only 3, 2, and 3 scored iterations out of 10 attempts for Housing, Credit G, and KC1. Its other attempts exhaust their allowance. This is an important allocation result, but weak scores may reflect truncated generation or unaffordable feedback rather than inferior completed ML proposals. Report completed/scored iterations, partial attempts, and token usage together.
- The report column called `Attempts` actually displays `completed_iterations / configured iterations`; for example, AIDE on Housing attempted 8 iterations and completed 7, while the report shows 7/10. Relabel this column and report actual attempted counts separately.
- All policies share a 10-attempt ceiling as well as the 50,000-token cap. Thus the capped AIDE experiment is also iteration-limited. Describe this explicitly.
- Budget-aware prompting retains upstream AIDE node selection. The LLM controls response scope and optional early stopping, but it does not freely choose the search policy or allocation schedule. Its baseline description should match that scope.
- The fixed schedule was selected separately for each target dataset using the other two datasets. All three selections chose weights [4,4,3,3,2,2,1,1,1,1]. Each frozen artifact has 18 evidence files, matching hashes, and excludes the target dataset's source hash. Call it the best of the three tested schedules on development data, not a globally optimal schedule.
- Upstream AIDE integrity verification passed for the vendored commit `ad73d227af481bea3de06f884f41b2993dd6453a`. The harness modifies transport, token accounting, task and environment prompts, and stopping behavior. Attribute the upstream implementation and LLM-assisted project code honestly.

## Accounting and reproduction

Within `runs/all_baselines_anthropic_50k_v2/`, final evaluations use 591,436 tokens with exact recorded usage. Development ledgers record 2,633,282 known tokens, including preserved retries/partial attempts, and one call with unknown provider usage. Total known usage in that directory is 3,224,718 tokens. Three failed development result attempts are saved in addition to 54 valid development runs. Earlier diagnostic run directories outside this root are outside these totals. These numbers are token accounting, not an independently reconciled provider invoice.

The exact experiment configuration exists at `baselines/configs/anthropic_sonnet_50k.json`. The generic README/default commands can instead select a 100k budget or another model. A reproduction command for a fresh output root using the existing prepared splits is:

```sh
uv sync --frozen --group dev
# Set ANTHROPIC_API_KEY securely in the execution environment.
uv run python -m baselines run-all \
  --config baselines/configs/anthropic_sonnet_50k.json \
  --data-root prepared_data \
  --run-root runs/reproduction_50k \
  --seed 42 --development-seeds 42 43 44
```

This command makes paid calls and reruns development selection. It was not executed as part of this audit. Use a new output directory: the runner refuses existing output paths and has no general resume command. The completed experiment required manual recovery; the temporary recovery script is not part of the deliverable. Include a documented recovery policy if practical.

The installation appendix should explain that `prepare` refuses to overwrite existing prepared data, name the actual case-sensitive `Data/` directory, state Python and dependency versions, explain provider sampling nondeterminism, and provide frozen-schedule evaluation commands for additional seeds without retuning. Update the README's stale statement that no paid evaluation results or tuned winning schedule are included.

## Baseline requirement interpretation

There are four evaluated baseline policies, so there is evidence for a multiple-baseline comparison using existing/LLM-assisted code. However, these are four AIDE-based conditions, not four independently published agents. The supplied requirement does not explicitly demand unrelated agent architectures; do not claim that it does. Clearly distinguish the published AIDE baseline from uniform allocation, development-selected schedules, and budget-aware prompting controls.

Primary AIDE references: https://arxiv.org/abs/2502.13138 and https://github.com/WecoAI/aideml .

## Priority before November 2

1. Write the ACM/IEEE manuscript with the required sections and installation/running appendix; render and check the five-page main-text limit.
2. Obtain independent held-out scores from the saved selected programs and include class-imbalance diagnostics for KC1.
3. Add repeated final evaluation runs using the already frozen schedules; report means and spread. If resources prevent this, disclose n=1 and the missing repetition evidence explicitly.
4. Document the duplicate-pattern issue, partial attempts, finite iteration ceiling, schedule selection protocol, and retry/token accounting.
5. Package source, license, lockfile, exact config, data/splits, frozen schedules, and results; update reproduction instructions.

Until these steps are addressed, the defensible description is a completed preliminary baseline pilot with submission materials still in preparation.
