# KC1 duplicate and split-integrity analysis

Follow-up completed: the [grouped-split sensitivity experiment](../kc1_grouped_sensitivity/report.md) retrained all four frozen selected programs locally. Its train/validation/test sizes are 1,264/423/422, with zero shared feature patterns. Grouped test accuracy is 85.07%–86.02%; positive recall is 10.77%–29.23%. The report distinguishes this sensitivity check from new agent-search results and documents prior development exposure of some newly assigned test rows.

## Decision

The current KC1 split has substantial exact feature overlap across training, validation, and test. A separate experiment with splits grouped by feature pattern is warranted before making claims about performance on previously unseen feature patterns. The current numbers remain reproducible results for the original row-random split and can be retained as preliminary evidence with this limitation stated.

For the current budget, no immediate paid rerun is necessary to document the issue. A local sensitivity analysis can retrain the four already selected programs on a predefined grouped split without LLM calls. That would evaluate the robustness of those frozen programs, not reproduce the full agents' search under the new protocol. A complete agent comparison on grouped data would require fresh agent runs and appropriately disjoint schedule development.

Prefer grouping over blindly deduplicating: some identical feature vectors have opposite labels, and the available data do not establish that all matching rows are accidental duplicate records of the same software module. Do not arbitrarily keep one conflicting label or relabel groups using test labels.

## Method and integrity

- Compared exact values of all 21 predictor columns, excluding `defects`. No rounding, tolerance-based grouping, or approximate matching was used.
- Verified the raw ARFF SHA-256 against the saved manifest and checked that each split reconstructs its assigned raw source rows (numeric comparisons allow only floating-point serialization tolerance).
- Verified that all 2,109 source row IDs appear exactly once across the saved splits. Thus the issue is repeated feature content, not overlapping source row IDs.
- Examined labels in all three splits solely for data-quality/conflict analysis. No model was scored on the test set and no model call or training was performed.
- Used existing independently replayed validation predictions for the descriptive subgroup comparisons below. These subgroups are post-hoc diagnostics, not new independent evaluation sets.

## Exact duplicates and conflicting labels

| Quantity | Count |
| --- | ---: |
| Total rows | 2,109 |
| Unique feature patterns | 1,192 |
| Feature patterns repeated at least twice | 177 |
| Rows belonging to repeated feature patterns | 1,094 |
| Unique complete rows, including label | 1,212 |
| Redundant identical labeled rows beyond the first occurrence | 897 |
| Feature patterns containing both labels | 20 |
| Rows belonging to those conflicting-label groups | 253 |
| Largest feature-pattern group | 112 |
| Feature groups spanning at least two splits | 132 |

The 253 rows are members of groups with mixed labels; this does not establish that all 253 labels are wrong. Different software modules can share the measured metrics while differing in unmeasured properties. Without reliable entity identifiers or label provenance, this analysis cannot distinguish measurement collisions, missing explanatory variables, annotation errors, and repeated records.

## Overlap between the existing splits

| Split pair | Shared feature patterns | Rows in second split with a feature match in first | Rows in second split with an identical feature-and-label match in first |
| --- | ---: | ---: | ---: |
| Train → validation | 73 | 208 / 422 (49.29%) | 207 |
| Train → test | 86 | 213 / 422 (50.47%) | 208 |
| Validation → test | 51 | 167 / 422 (39.57%) | 162 |

Ten train/validation-shared groups and twelve train/test-shared groups contain mixed labels across the respective pair. A group may contain many negative examples and very few positive examples.

The original test split therefore does not solve the feature-overlap issue. It remains useful for measuring performance under the original row-split protocol, but it should not be described as exclusively new feature patterns.

## What the existing validation predictions show

The overlapping validation subset contains 208 rows: **207 negative and 1 positive**. The subset without an exact training feature match contains 214 rows: **150 negative and 64 positive**.

| Predictor | All validation rows | Feature patterns seen in training (208 rows) | Feature patterns unseen in training (214 rows) |
| --- | ---: | ---: | ---: |
| Training majority-class reference | 84.60% | 99.52% | 70.09% |
| Exact training-feature lookup, majority fallback | 84.36% | 99.04% | 70.09% |
| AIDE capped | 86.73% | 99.52% | 74.30% |
| Equal allocation | 86.49% | 99.52% | 73.83% |
| Fixed schedule | 85.78% | 99.52% | 72.43% |
| Budget-aware prompting | 86.49% | 99.52% | 73.83% |

The lookup diagnostic derives each matching group's majority label from training data only; ties and unmatched rows use the overall training majority label. Neither validation nor test labels are used to construct it.

All four selected programs predict the negative class for every overlapping validation row. Their 99.52% accuracy on this subset is exactly achieved by the majority-class reference. This does **not** demonstrate that the programs memorized duplicate training labels. It shows that overall accuracy combines a large, nearly all-negative overlapping subset with a harder, more positive subset.

All observed accuracy differences among the four policies occur in the subset without exact training matches: AIDE gets 159/214 correct, equal allocation and budget-aware prompting each get 158/214, and the fixed schedule gets 155/214. The rankings are unchanged, and the AIDE lead over equal/budget-aware remains one example. This is not evidence of a reliable policy difference.

The subgroup accuracy difference cannot be interpreted as the causal effect of duplicate leakage: class prevalence also changes sharply, and the models were selected on the full validation split. Excluding overlapping rows after selection does not produce a fresh unbiased test score.

## Recommended protocol

For a future experiment intended to measure generalization to new patterns:

1. Define a feature-group ID from the full predictor tuple, with the target excluded. Keep all rows from each group in exactly one split, including groups with conflicting labels.
2. Use one predefined, deterministic grouped partition with approximate train/validation/test proportions and class balance. Large groups (up to 112 rows here) mean exact proportions may be infeasible. Record the realized sizes and label counts.
3. Verify zero feature-group overlap. Fit preprocessing on training data, select solutions on validation only, and score the frozen selected solution on test only.
4. Report accuracy alongside balanced accuracy, positive-class recall, F1, and a majority-class reference. If the objective is equal importance for unique patterns, additionally report a group-weighted metric with the weighting rule specified in advance.
5. Keep the original experiment and any new grouped experiment separately identified. The fixed schedules for Housing and Credit G were partly developed on KC1, so KC1's data composition can affect their development ranking; target-dataset exclusion remains intact. A full revised protocol should reconsider affected development evidence rather than silently replacing its dataset.

For a sensitivity check with no API costs, freeze the existing four selected programs and their hyperparameters before constructing/evaluating the grouped split. Report their locally retrained scores explicitly as **frozen-program sensitivity results**, not as newly searched agent baseline results. Use a separately identified repaired version if fixing the previously audited program issues; do not conflate repaired and original programs.

For the current single-seed midterm pilot, retain the original KC1 results, disclose the overlap and class composition, and avoid treating KC1 as strong evidence for policy superiority. Multiple seeds are a separate question from whether a split isolates feature patterns.

## Artifacts and reproduction

- [Summary and subgroup counts](summary.json)
- [Every feature group and per-split counts](feature_groups.csv)
- [Conflicting-label groups](conflicting_groups.csv)
- [Every source row's split and feature-group assignment](row_groups.csv)
- [Analysis script](../../scripts/audit_kc1_duplicates.py)

From the project root:

```sh
uv run python scripts/audit_kc1_duplicates.py
```

The script uses the existing raw/prepared data and, when present, saved validation predictions from the selected-program audit. It performs no paid API calls. The original dataset splits and experiment results are preserved.
