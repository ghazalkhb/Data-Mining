"""Independently score the final-method runs (gated_feedback, three_state_feedback) on the original test splits.

Reuses, unchanged, the selection, isolated worker and scoring functions of
scripts/evaluate_original_test_splits.py (fingerprinted by midterm_v1), so the
new policy is scored exactly like the pilot policies and B5. Local fitting only;
no LLM calls. The plan is written before any selected program is executed.

    uv run python scripts/evaluate_final_methods_test.py --policy gated_feedback --budget 50000 \
        --runs runs/gated_feedback_50k_v2 \
        --output runs/gated_feedback_50k_test_v2 \
        --report reports/gated_feedback_50k_test_v2
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_original_test_splits import (
    TASKS,
    digest,
    read_json,
    require,
    score_predictions,
    select_by_validation,
    write_json,
)

FROZEN_EVALUATOR = ROOT / "scripts/evaluate_original_test_splits.py"
PILOT_RESULTS = ROOT / "reports/original_test_evaluation_v1/results.json"
B5_RESULTS = ROOT / "reports/feedback_heuristic_test_v1/results.json"
from baselines.gated_feedback.__main__ import config_for

POLICIES = {"gated_feedback": "protocols/amendment_gated_feedback_v2",
            "three_state_feedback": "protocols/amendment_three_state_feedback_v1"}
POLICY = "gated_feedback"  # set from --policy in __main__

SECRET_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY")


def admit(task, run_dir, budget):
    """Check the saved run against the frozen controls before scoring it."""
    saved = read_json(run_dir / "result.json")
    config = read_json(run_dir / "config.json")
    manifest_path = ROOT / "prepared_data" / task / "manifest.json"
    checks = {
        "baseline": saved["baseline"] == POLICY,
        "task": saved["task"] == task,
        "role_evaluation": saved["role"] == "evaluation",
        "seed_42": saved["seed"] == 42,
        "frozen_config": config == config_for(budget),
        "split_manifest": saved["split_manifest_sha256"] == digest(manifest_path),
        "usage_exact": saved["usage_exact"] is True,
        "within_budget": saved["within_budget"] is True and saved["tokens_used"] <= saved["total_tokens"] == budget,
    }
    events = [json.loads(line) for line in (run_dir / "tokens.jsonl").read_text().splitlines() if line.strip()]
    checks["ledger_reconciles"] = sum(e["charged_tokens"] for e in events) == saved["tokens_used"]
    return saved, checks


def main(runs, output, report, budget):
    require(not output.exists() and not report.exists(), "Use fresh output folders; no automatic re-scoring")
    amendment = POLICIES[POLICY]
    plan = {"scope": f"Independent original-split test scoring of {POLICY} at {budget:,} tokens ({amendment})",
            "policy": POLICY,
            "budget": budget,
            "evaluator_functions": str(FROZEN_EVALUATOR.relative_to(ROOT)),
            "evaluator_sha256": digest(FROZEN_EVALUATOR),
            "wrapper_sha256": digest(Path(__file__)),
            "amendment_checksums_sha256": digest(ROOT / amendment / "checksums.json"),
            "llm_calls": 0, "cells": []}
    for task in TASKS:
        run_dir = runs / "evaluation" / task / POLICY / "seed42"
        saved, checks = admit(task, run_dir, budget)
        cell = {"task": task, "baseline": POLICY, "run": str(run_dir), "status": saved["status"],
                "error": saved["error"], "agent_tokens": saved["tokens_used"], "admission": checks,
                "attempted_iterations": saved["attempted_iterations"],
                "completed_iterations": saved["completed_iterations"]}
        if saved["best_validation_metric"] is not None:
            manifest = read_json(ROOT / "prepared_data" / task / "manifest.json")
            selected = select_by_validation(read_json(run_dir / "journal.json"), manifest["maximize"])
            require(selected["code"] == (run_dir / "best_solution.py").read_text(), f"selection/source mismatch: {task}")
            require(selected["metric"] == saved["best_validation_metric"], f"validation metric mismatch: {task}")
            cell.update(selected_node_id=selected["id"], saved_validation_metric=selected["metric"],
                        source_sha256=digest(run_dir / "best_solution.py"))
        plan["cells"].append(cell)
    output.mkdir(parents=True)
    report.mkdir(parents=True)
    write_json(report / "evaluation_plan.json", plan)

    results = []
    for cell in plan["cells"]:
        task = cell["task"]
        row = {**cell, "metrics": {}}
        if not all(cell["admission"].values()) or "source_sha256" not in cell:
            row["scoring"] = "not scored: " + ("no valid solution" if "source_sha256" not in cell else "admission failed")
            results.append(row)
            continue
        folder = ROOT / "prepared_data" / task
        manifest = read_json(folder / "manifest.json")
        target = manifest["target"]
        destination = output / task
        destination.mkdir()
        shutil.copyfile(Path(cell["run"]) / "best_solution.py", destination / "selected_solution.py")
        validation, test = pd.read_csv(folder / "validation.csv"), pd.read_csv(folder / "test.csv")
        feature_file = destination / "evaluator_test_features.csv"
        test.drop(columns=target).to_csv(feature_file, index=False)
        with tempfile.TemporaryDirectory(prefix="final-method-test-") as tmp:
            workspace = Path(tmp)
            (workspace / "input").mkdir()
            (workspace / "working").mkdir()
            for split in ("train", "validation"):
                shutil.copyfile(folder / f"{split}.csv", workspace / "input" / f"{split}.csv")
            source = workspace / "solution.py"
            shutil.copyfile(destination / "selected_solution.py", source)
            env = {k: v for k, v in os.environ.items() if k not in SECRET_KEYS}
            env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            try:
                proc = subprocess.run(
                    [sys.executable, str(FROZEN_EVALUATOR), "--worker", str(source), str(workspace),
                     str(destination), str(feature_file), target],
                    check=False, env=env, capture_output=True, text=True, timeout=300)
                (destination / "process_stderr.txt").write_text(proc.stderr)
                execution = read_json(destination / "execution.json")
                require(proc.returncode == 0 and execution["status"] == "completed", f"Worker failed: {execution}")
                require(not execution["blocked_accesses"], "Prohibited access attempted")
                require(execution["source_sha256"] == cell["source_sha256"], "Executed source differs")
                for split, frame in (("validation", validation), ("test", test)):
                    pred = np.load(destination / f"{split}_predictions.npy", allow_pickle=False)
                    row["metrics"][split] = score_predictions(task, frame[target], pred)
                row["scoring"] = "completed"
            except Exception as exc:  # noqa: BLE001 -- report failures; never retry or substitute
                row.update(scoring=f"error: {type(exc).__name__}: {exc}", metrics={})
        results.append(row)
        write_json(destination / "result.json", row)

    pilot = read_json(PILOT_RESULTS)
    write_json(report / "results.json", {"llm_calls": 0, "results": results,
                                          "evaluation_plan_sha256": digest(report / "evaluation_plan.json")})
    write_report(report, results, pilot, budget)
    print(f"REPORT {report / 'report.md'}")


def fmt(task, value):
    return f"{value:.4f}" if task == "california_housing" else f"{value:.2%}"


def write_report(report, results, pilot, budget):
    key = {"california_housing": "rmse", "credit_g": "accuracy", "kc1": "accuracy"}
    order = ("aide_capped", "equal_allocation", "fixed_schedule", "budget_aware")
    table = {(r["task"], r["baseline"]): r for r in pilot["results"]}
    intro = ("Scored with the unchanged midterm_v1 evaluator functions and isolated worker: the validation-selected "
             "program is refitted on train only, receives feature-only test queries, and labels stay with the evaluator. "
             "No LLM calls. Single seed (42), n = 1 per cell: descriptive only, no ranking or significance claims.")
    title = f"# {POLICY} at {budget:,} tokens: original-split test evaluation"
    lines = [title, "", intro, ""]
    if budget != 50_000:
        lines += [(f"The table below lists the 50,000-token results for reference only; this run used {budget:,} tokens. "
                  "Compare it with baselines run at the same budget."), ""]
    lines += ["## Test results next to the 50,000-token midterm_v1 pilot and B5", "",
             "| Policy | California Housing RMSE ↓ | Credit G accuracy ↑ | KC1 accuracy ↑ |", "| --- | ---: | ---: | ---: |"]
    for policy in order:
        cells = [table.get((t, policy)) for t in TASKS]
        lines.append(f"| {policy} | " + " | ".join(
            fmt(t, c["metrics"]["test"][key[t]]) if c and c.get("status") == "completed" else "N/A"
            for t, c in zip(TASKS, cells)) + " |")
    b5 = {r["task"]: r for r in read_json(B5_RESULTS)["results"]}
    lines.append("| feedback_heuristic (B5, amendment) | " + " | ".join(
        fmt(t, b5[t]["metrics"]["test"][key[t]]) if b5.get(t, {}).get("scoring") == "completed" else "N/A"
        for t in TASKS) + " |")
    mine = {r["task"]: r for r in results}
    lines.append(f"| **{POLICY}** ({budget:,} tokens, amendment) | " + " | ".join(
        fmt(t, mine[t]["metrics"]["test"][key[t]]) if mine[t].get("scoring") == "completed" else "N/A"
        for t in TASKS) + " |")
    lines += ["", f"## {POLICY} details", "",
              f"| Dataset | Run status | Attempts (completed/attempted) | Tokens / {budget:,} | Validation | Test | Admission checks | Scoring |",
              "| --- | --- | --- | ---: | ---: | ---: | --- | --- |"]
    for t in TASKS:
        r = mine[t]
        val = fmt(t, r["metrics"]["validation"][key[t]]) if r["metrics"] else "N/A"
        tst = fmt(t, r["metrics"]["test"][key[t]]) if r["metrics"] else "N/A"
        failed = [k for k, ok in r["admission"].items() if not ok]
        lines.append(f"| {t} | {r['status']} | {r['completed_iterations']}/{r['attempted_iterations']} | "
                     f"{r['agent_tokens']:,} | {val} | {tst} | {'all passed' if not failed else 'FAILED: ' + ', '.join(failed)} | {r['scoring']} |")
    lines += ["", "## Classification diagnostics (test)", "",
              "| Dataset | Accuracy | Balanced accuracy | Positive precision | Positive recall | Positive F1 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for t in ("credit_g", "kc1"):
        m = mine[t]["metrics"].get("test")
        if m:
            lines.append(f"| {t} | {m['accuracy']:.2%} | {m['balanced_accuracy']:.2%} | {m['positive_precision']:.2%} | "
                         f"{m['positive_recall']:.2%} | {m['positive_f1']:.4f} |")
    caveat = ("KC1 caveats from midterm_v1 apply: the training-majority reference reaches 84.60% test accuracy, and "
              "about half of the original test rows share exact feature patterns with training.")
    lines += ["", caveat, ""]
    (report / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=tuple(POLICIES), required=True)
    parser.add_argument("--budget", type=int, choices=(50_000, 100_000), required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    POLICY = args.policy
    main(args.runs.resolve(), args.output.resolve(), args.report.resolve(), args.budget)
