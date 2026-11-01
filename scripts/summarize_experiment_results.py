"""Summarize saved individual runs and policy differences without new experiments."""

import argparse
import hashlib
import itertools
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("aide_capped", "equal_allocation", "fixed_schedule", "budget_aware")
RATE_METRICS = {
    "accuracy",
    "balanced_accuracy",
    "positive_precision",
    "positive_recall",
    "feature_group_weighted_accuracy",
}
METRICS = (
    "rmse",
    "accuracy",
    "balanced_accuracy",
    "positive_precision",
    "positive_recall",
    "positive_f1",
    "feature_group_weighted_accuracy",
)


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def descriptive(values):
    observed = [float(v) for v in values if v is not None and math.isfinite(v)]
    n = len(observed)
    return {
        "n_values": n,
        "n_records": len(values),
        "missing_values": len(values) - n,
        "mean": statistics.mean(observed) if n else None,
        "sample_sd": statistics.stdev(observed) if n >= 2 else None,
        "sd_degrees_of_freedom": 1,
        "sd_note": "Sample standard deviation across runs"
        if n >= 2
        else "Unavailable: fewer than two observed runs; not zero",
    }


def difference(metric, a, b):
    raw = a - b
    return {
        "raw_difference_a_minus_b": raw,
        "favorable_difference_for_a": -raw if metric == "rmse" else raw,
        "display_difference_a_minus_b": 100 * raw if metric in RATE_METRICS else raw,
        "display_unit": "percentage_points"
        if metric in RATE_METRICS
        else ("RMSE_$100000" if metric == "rmse" else "F1_score_units"),
    }


def summarize_metrics(runs):
    buckets = defaultdict(list)
    unique = set()
    for run in runs:
        for split, metrics in run["metrics"].items():
            for metric in METRICS:
                if metric not in metrics:
                    continue
                key = (
                    run["track"],
                    run["task"],
                    run["policy"],
                    run["is_reference"],
                    split,
                    metric,
                )
                identity = (*key, run["seed"])
                if identity in unique:
                    raise ValueError(
                        "Duplicate track/dataset/policy/split/metric/seed; replays are not repetitions"
                    )
                unique.add(identity)
                buckets[key].append((run["seed"], metrics[metric]))
    rows = []
    for key, entries in sorted(buckets.items()):
        track, task, policy, reference, split, metric = key
        rows.append(
            {
                "track": track,
                "task": task,
                "policy": policy,
                "is_reference": reference,
                "split": split,
                "metric": metric,
                "seeds": [seed for seed, _ in entries],
                **descriptive([value for _, value in entries]),
            }
        )
    return rows


def policy_differences(runs):
    cells = defaultdict(dict)
    for run in runs:
        if run["is_reference"]:
            continue
        for split, metrics in run["metrics"].items():
            for metric in METRICS:
                if metric in metrics:
                    key = (run["track"], run["task"], split, metric)
                    cells[key].setdefault(run["policy"], {})[run["seed"]] = metrics[
                        metric
                    ]
    output = []
    for (track, task, split, metric), policies in sorted(cells.items()):
        names = [p for p in POLICIES if p in policies]
        for a, b in itertools.combinations(names, 2):
            seeds = sorted(set(policies[a]) & set(policies[b]))
            if not seeds:
                continue
            pairs = [policies[a][seed] - policies[b][seed] for seed in seeds]
            stats = descriptive(pairs)
            output.append(
                {
                    "track": track,
                    "task": task,
                    "split": split,
                    "metric": metric,
                    "policy_a": a,
                    "policy_b": b,
                    "matched_seeds": seeds,
                    "n_matched_pairs": len(seeds),
                    "sample_sd_of_paired_differences": stats["sample_sd"],
                    **difference(
                        metric,
                        statistics.mean(policies[a][s] for s in seeds),
                        statistics.mean(policies[b][s] for s in seeds),
                    ),
                }
            )
    return output


def metric_text(metric, value):
    if value is None:
        return "—"
    if metric in RATE_METRICS:
        return f"{value:.2%}"
    return f"{value:.6f}" if metric == "rmse" else f"{value:.4f}"


def sd_text(metric, value):
    if value is None:
        return "—"
    return (
        f"{100 * value:.2f} pp"
        if metric in RATE_METRICS
        else metric_text(metric, value)
    )


def write_report(output, runs, summaries, pairs, development):
    index = {
        (r["track"], r["task"], r["policy"], r["split"], r["metric"]): r
        for r in summaries
    }
    lines = [
        "# Run-level descriptive statistics and policy differences",
        "",
        "This report summarizes existing results only. No new model fitting, agent search, paid call, or seed was added.",
        "",
        "## What the mean and standard deviation mean here",
        "",
        (
            "Each final agent policy/dataset cell has one evaluation seed (42). Its arithmetic mean equals its individual observed score. "
            "A sample standard deviation requires at least two independent run observations and is reported as unavailable, "
            "not zero. The grouped KC1 sensitivity track also has one partition and one model seed. "
            "Validation and test scores, datasets, local replays, individual test rows, and the two KC1 tracks are never pooled as repetitions."
        ),
        "",
        (
            "Development schedules have three stored seeds per development dataset/schedule/fold; their genuine across-seed "
            "means and sample SDs are reported in a separate section. They do not supply uncertainty for the four final policies. "
            "No confidence intervals, significance tests, or claims of a reliable policy ranking are inferred from n=1."
        ),
        "",
        "## Original agent pilot: individual scores and means",
        "",
        (
            "For each row, seed=42 and n=1; the displayed mean is also the individual-run score. "
            "Housing uses RMSE in $100,000 units (lower is better); the classification datasets use accuracy (higher is better). "
            "All final metrics were independently computed from predictions."
        ),
        "",
        "| Dataset | Policy | n | Validation mean / individual | Validation SD | Test mean / individual | Test SD |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for task in ("california_housing", "credit_g", "kc1"):
        metric = "rmse" if task == "california_housing" else "accuracy"
        for policy in POLICIES:
            val = index[("original_agent_pilot", task, policy, "validation", metric)]
            test = index[("original_agent_pilot", task, policy, "test", metric)]
            lines.append(
                f"| {task} | {policy} | {test['n_values']} | {metric_text(metric, val['mean'])} | {sd_text(metric, val['sample_sd'])} | {metric_text(metric, test['mean'])} | {sd_text(metric, test['sample_sd'])} |"
            )
    lines += [
        "",
        "## Original test score differences versus capped AIDE",
        "",
        (
            "Difference is policy minus AIDE. Negative Housing RMSE differences are favorable; positive accuracy differences are favorable. "
            "Classification differences are percentage points, not relative percentages. Every comparison uses one matched seed; "
            "SD of paired differences is unavailable."
        ),
        "",
        "| Dataset | Policy | Difference versus AIDE | Unit | Matched seeds | Difference SD |",
        "| --- | --- | ---: | --- | ---: | ---: |",
    ]
    for task in ("california_housing", "credit_g", "kc1"):
        metric = "rmse" if task == "california_housing" else "accuracy"
        base = index[("original_agent_pilot", task, "aide_capped", "test", metric)][
            "mean"
        ]
        for policy in POLICIES[1:]:
            value = index[("original_agent_pilot", task, policy, "test", metric)][
                "mean"
            ]
            delta = difference(metric, value, base)
            text = (
                f"{delta['display_difference_a_minus_b']:+.6f}"
                if metric == "rmse"
                else f"{delta['display_difference_a_minus_b']:+.2f}"
            )
            lines.append(
                f"| {task} | {policy} | {text} | {delta['display_unit']} | 1 | — |"
            )
    lines += [
        "",
        (
            "The full pairwise CSV includes all six policy pairs, all available shared metrics, "
            "and separate validation/test comparisons. These are descriptive score differences; the same seed label "
            "does not guarantee identical provider sampling between policies."
        ),
    ]
    for track, title in (
        ("original_agent_pilot", "KC1 original-split test diagnostics"),
        (
            "grouped_frozen_program_sensitivity",
            "KC1 grouped sensitivity test diagnostics",
        ),
    ):
        lines += [
            "",
            f"## {title}",
            "",
            (
                "Positive means defective=True. Each metric has one observation; all sample SDs are unavailable. "
                "The majority reference is determined from training labels, predicts no defects, and is not an extra agent run."
            ),
            "",
            "| Policy/program origin | Accuracy | Balanced accuracy | Defect recall | Defect F1 | Accuracy minus majority (pp) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        cells = [r for r in runs if r["track"] == track and r["task"] == "kc1"]
        majority = next(r for r in cells if r["is_reference"])["metrics"]["test"][
            "accuracy"
        ]
        for row in cells:
            m = row["metrics"]["test"]
            lines.append(
                f"| {row['policy']} | {m['accuracy']:.2%} | {m['balanced_accuracy']:.2%} | {m['positive_recall']:.2%} | {m['positive_f1']:.4f} | {100 * (m['accuracy'] - majority):+.2f} |"
            )
        if track == "grouped_frozen_program_sensitivity":
            lines += [
                "",
                (
                    "This is local retraining of frozen selected programs on the saved grouped split, not a new allocation-policy search. "
                    "Its validation and test metric summaries are separately identified in the CSV/JSON; it is not a second seed of the original experiment."
                ),
            ]
    lines += [
        "",
        "## Development schedule means and sample standard deviations",
        "",
        (
            "Each row uses development seeds 42, 43, and 44 on one fixed original data split (n=3). "
            "The held-out target names the schedule-selection fold; the development dataset supplies the metric. "
            "SD uses denominator n−1. These are saved development validation metrics extracted through AIDE feedback, "
            "possibly rounded in the original execution output, not independently recomputed test scores."
        ),
        "",
        "| Held-out target | Development dataset | Candidate schedule | n | Mean validation metric | Sample SD |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in development:
        lines.append(
            f"| {row['held_out_target']} | {row['development_dataset']} | {row['candidate']} | {row['n_values']} | {metric_text(row['metric'], row['mean'])} | {sd_text(row['metric'], row['sample_sd'])} |"
        )
    lines += [
        "",
        (
            "This section uses only the 54 balanced, valid development evidence files referenced by the three frozen schedule artifacts. "
            "Historical failed/partial recovery attempts are retained in their original logs and cost records; they are not silently converted "
            "to successful scores or additional repetitions. Each task/seed/candidate appears once per fold. "
            "No mean or SD is computed by mixing different datasets or selection folds."
        ),
        "",
        "## Interpretation",
        "",
        (
            "On the original test splits, budget-aware has the lowest Housing RMSE, fixed allocation has the highest Credit G accuracy, "
            "and equal allocation has the highest KC1 accuracy. The KC1 equal-versus-AIDE accuracy difference is one example out of 422. "
            "KC1's majority accuracy is already 84.60%, and defect recall remains low. Report the full diagnostics alongside accuracy."
        ),
        "",
        (
            "The original KC1 split has feature overlap across train/test, and the grouped track has prior program-development exposure "
            "to some newly assigned test rows. Both retain their existing limitations and are interpreted separately. "
            "The current statistics do not resolve uncertainty across independent agent runs."
        ),
        "",
        "## Reproduction and files",
        "",
        "- [Individual run records](individual_runs.csv): seed, validation/test metrics, original tokens and iteration counts where available.",
        "- [All metric summaries](metric_summaries.csv): means and explicit blank SDs for n=1; JSON stores unavailable SD as null.",
        "- [All pairwise policy differences](policy_differences.csv): signed raw differences, display units, matched seeds, and paired-difference SD.",
        "- [Individual development runs](development_runs.csv).",
        "- [Development summaries](development_summaries.csv).",
        "- [Full structured summary and source hashes](summary.json).",
        "",
        "```sh",
        "uv run python scripts/summarize_experiment_results.py --output reports/statistical_summary_reproduction",
        "```",
        "",
        "The script reads saved artifacts, verifies the frozen controls, and makes no API calls.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def main(output):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.freeze_experiment_protocol import verify

    verify(ROOT / "protocols/midterm_v1")
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    inputs = [
        ROOT / "reports/original_test_evaluation_v1/results.json",
        ROOT / "reports/original_test_evaluation_v1/evaluation_plan.json",
        ROOT / "reports/kc1_grouped_sensitivity/results.json",
        ROOT / "reports/kc1_grouped_sensitivity/protocol.json",
    ]
    original, original_plan, grouped, grouped_plan = map(read_json, inputs)
    runs = []
    for row in original["results"] + original["references"]:
        if row["status"] != "completed":
            raise ValueError(
                "An unsuccessful evaluation must be included as a failure, not silently summarized as successful"
            )
        reference = row["baseline"].endswith("reference")
        run = {
            "track": "original_agent_pilot",
            "task": row["task"],
            "policy": row["baseline"],
            "seed": None if reference else original_plan["seed"],
            "is_reference": reference,
            "metrics": row["metrics"],
        }
        if not reference:
            source_result = ROOT / Path(row["source"]).parent / "result.json"
            if digest(source_result) != row["saved_result_sha256"]:
                raise ValueError("Original run provenance changed")
            raw = read_json(source_result)
            run.update(
                original_agent_tokens=raw["tokens_used"],
                original_attempted_iterations=raw["attempted_iterations"],
                original_completed_iterations=raw["completed_iterations"],
                original_usage_exact=raw["usage_exact"],
                original_stopping_status=raw["status"],
            )
        runs.append(run)
    for row in grouped["results"]:
        reference = row["program_origin"] == "train_majority_reference"
        runs.append(
            {
                "track": "grouped_frozen_program_sensitivity",
                "task": "kc1",
                "policy": row["program_origin"],
                "seed": None
                if reference
                else grouped_plan["model_seed_in_frozen_sources"],
                "is_reference": reference,
                "metrics": row["metrics"],
                "new_llm_tokens": 0,
            }
        )
    summaries, pairs = summarize_metrics(runs), policy_differences(runs)
    candidate_map = {
        json.dumps(weights): name
        for name, weights in read_json(
            ROOT / "protocols/midterm_v1/schedule_candidates.json"
        ).items()
    }
    development_runs, development_groups = [], defaultdict(list)
    for path in sorted((ROOT / "protocols/midterm_v1/frozen_schedules").glob("*.json")):
        schedule = read_json(path)
        for evidence in schedule["evidence"]:
            source = ROOT / evidence["path"]
            if digest(source) != evidence["sha256"]:
                raise ValueError("Development evidence changed")
            raw = read_json(source)
            row = {
                "held_out_target": path.stem,
                "development_dataset": raw["task"],
                "candidate": candidate_map[json.dumps(raw["weights"])],
                "seed": raw["seed"],
                "metric": raw["metric"],
                "value": raw["best_validation_metric"],
                "tokens_used": raw["tokens_used"],
                "source": str(source.relative_to(ROOT)),
                "source_sha256": evidence["sha256"],
            }
            development_runs.append(row)
            development_groups[
                (
                    row["held_out_target"],
                    row["development_dataset"],
                    row["candidate"],
                    row["metric"],
                )
            ].append(row)
    development = []
    for (target, task, candidate, metric), rows in sorted(development_groups.items()):
        seeds = sorted(row["seed"] for row in rows)
        if seeds != [42, 43, 44]:
            raise ValueError("Development group is duplicated or unbalanced")
        development.append(
            {
                "held_out_target": target,
                "development_dataset": task,
                "candidate": candidate,
                "metric": metric,
                "seeds": seeds,
                **descriptive([r["value"] for r in rows]),
            }
        )
    if len(original["results"]) != 12 or len(development_runs) != 54:
        raise ValueError("Unexpected experiment coverage")
    output.mkdir(parents=True)
    flat = []
    for run in runs:
        row = {k: v for k, v in run.items() if k != "metrics"}
        for split, metrics in run["metrics"].items():
            row[split + "_rows"] = metrics["rows"]
            for metric in METRICS:
                if metric in metrics:
                    row[split + "_" + metric] = metrics[metric]
        flat.append(row)
    for name, rows in (
        ("individual_runs", flat),
        ("metric_summaries", summaries),
        ("policy_differences", pairs),
        ("development_runs", development_runs),
        ("development_summaries", development),
    ):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)
    payload = {
        "source_files": {str(path.relative_to(ROOT)): digest(path) for path in inputs},
        "frozen_protocol": "midterm_v1",
        "protocol_inventory_sha256": digest(
            ROOT / "protocols/midterm_v1/checksums.json"
        ),
        "summary_script_sha256": digest(Path(__file__)),
        "evaluation_sd_policy": "n=1 => sample_sd=null, not zero; no pooling of splits/tracks/datasets/replays",
        "individual_runs": runs,
        "metric_summaries": summaries,
        "policy_differences": pairs,
        "development_individual_runs": development_runs,
        "development_summaries": development,
        "llm_calls": 0,
    }
    (output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_report(output, runs, summaries, pairs, development)
    print(
        json.dumps(
            {
                "report": str(output / "report.md"),
                "original_agent_runs": 12,
                "grouped_frozen_program_runs": 4,
                "development_runs": len(development_runs),
                "development_summary_groups": len(development),
                "llm_calls": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/statistical_summary_v1"
    )
    args = parser.parse_args()
    main(args.output.resolve())
