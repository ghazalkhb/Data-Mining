"""Independently score the ZEBRA runs (amendment_zebra_v1) on the original test splits.

Same isolated worker and scoring functions as scripts/evaluate_original_test_splits.py.
Admission allows exactly one config difference from midterm_v1 (search.num_drafts,
which must equal ZEBRA's recorded choice) and requires controller + agent tokens
to stay within 50,000. Local only; no LLM calls.

    uv run python scripts/evaluate_zebra_test.py
"""

import argparse
import copy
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
FROZEN_CONFIG = ROOT / "protocols/midterm_v1/agent_config.json"
PILOT_RESULTS = ROOT / "reports/original_test_evaluation_v1/results.json"
HEURISTIC_RESULTS = ROOT / "reports/feedback_heuristic_test_v1/results.json"
POLICY = "zebra"
SECRET_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY")
KEY = {"california_housing": "rmse", "credit_g": "accuracy", "kc1": "accuracy"}


def admit(task, run_dir, side_dir):
    summary = read_json(side_dir / "zebra_summary.json")
    controller = [json.loads(line) for line in (side_dir / "controller_tokens.jsonl").read_text().splitlines() if line]
    if summary.get("status") == "controller_error":
        return None, summary, {"controller_call": False}
    saved = read_json(run_dir / "result.json")
    config = read_json(run_dir / "config.json")
    expected = copy.deepcopy(read_json(FROZEN_CONFIG))
    expected["search"]["num_drafts"] = summary["num_drafts"]
    events = [json.loads(line) for line in (run_dir / "tokens.jsonl").read_text().splitlines() if line.strip()]
    controller_tokens = sum(e["charged_tokens"] for e in controller)
    checks = {
        "baseline": saved["baseline"] == POLICY and saved["task"] == task,
        "role_seed": saved["role"] == "evaluation" and saved["seed"] == 42,
        "config_only_num_drafts_differs": config == expected,
        "split_manifest": saved["split_manifest_sha256"] == digest(ROOT / "prepared_data" / task / "manifest.json"),
        "usage_exact": saved["usage_exact"] is True and all(e["usage_known"] for e in controller),
        "agent_ledger_reconciles": sum(e["charged_tokens"] for e in events) == saved["tokens_used"],
        "controller_ledger_reconciles": controller_tokens == summary["controller"]["controller_tokens"],
        "total_within_50k": saved["tokens_used"] + controller_tokens <= 50_000,
    }
    return saved, summary, checks


def main(runs, output, report):
    require(not output.exists() and not report.exists(), "Use fresh output folders; no automatic re-scoring")
    plan = {"scope": "Independent original-split test scoring of zebra (amendment_zebra_v1)",
            "evaluator_sha256": digest(FROZEN_EVALUATOR), "wrapper_sha256": digest(Path(__file__)),
            "amendment_checksums_sha256": digest(ROOT / "protocols/amendment_zebra_v1/checksums.json"),
            "llm_calls": 0, "cells": []}
    for task in TASKS:
        run_dir = runs / "evaluation" / task / POLICY / "seed42"
        saved, summary, checks = admit(task, run_dir, run_dir.with_name("seed42_zebra"))
        cell = {"task": task, "run": str(run_dir), "admission": checks,
                "status": summary.get("status"), "error": summary.get("error"),
                "num_drafts": summary.get("num_drafts"), "fallback": summary.get("controller", {}).get("fallback"),
                "allocation_tokens": summary.get("allocation_tokens"),
                "controller_tokens": summary.get("controller", {}).get("controller_tokens"),
                "agent_tokens": saved["tokens_used"] if saved else None,
                "attempted_iterations": saved["attempted_iterations"] if saved else None,
                "completed_iterations": saved["completed_iterations"] if saved else None}
        if saved and saved["best_validation_metric"] is not None:
            manifest = read_json(ROOT / "prepared_data" / task / "manifest.json")
            selected = select_by_validation(read_json(run_dir / "journal.json"), manifest["maximize"])
            require(selected["code"] == (run_dir / "best_solution.py").read_text(), f"selection/source mismatch: {task}")
            require(selected["metric"] == saved["best_validation_metric"], f"validation metric mismatch: {task}")
            cell["source_sha256"] = digest(run_dir / "best_solution.py")
        plan["cells"].append(cell)
    output.mkdir(parents=True)
    report.mkdir(parents=True)
    write_json(report / "evaluation_plan.json", plan)

    results = []
    for cell in plan["cells"]:
        task, row = cell["task"], {**cell, "metrics": {}}
        if not all(cell["admission"].values()) or "source_sha256" not in cell:
            row["scoring"] = "not scored: " + ("no valid solution" if "source_sha256" not in cell else "admission failed")
            results.append(row)
            continue
        folder = ROOT / "prepared_data" / task
        target = read_json(folder / "manifest.json")["target"]
        destination = output / task
        destination.mkdir()
        shutil.copyfile(Path(cell["run"]) / "best_solution.py", destination / "selected_solution.py")
        validation, test = pd.read_csv(folder / "validation.csv"), pd.read_csv(folder / "test.csv")
        feature_file = destination / "evaluator_test_features.csv"
        test.drop(columns=target).to_csv(feature_file, index=False)
        with tempfile.TemporaryDirectory(prefix="zebra-test-") as tmp:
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
    write_json(report / "results.json", {"llm_calls": 0, "results": results,
                                          "evaluation_plan_sha256": digest(report / "evaluation_plan.json")})
    write_report(report, results)
    print(f"REPORT {report / 'report.md'}")


def fmt(task, value):
    return f"{value:.4f}" if task == "california_housing" else f"{value:.2%}"


def write_report(report, results):
    intro = ("Scored with the unchanged midterm_v1 evaluator functions and isolated worker. No LLM calls. "
             "Single seed (42), n = 1 per cell: descriptive only, no ranking or significance claims.")
    lines = ["# ZEBRA (adapted to AIDE): original-split test evaluation", "", intro, "",
             "## Test results next to earlier policies", "",
             "| Policy | California Housing RMSE ↓ | Credit G accuracy ↑ | KC1 accuracy ↑ |", "| --- | ---: | ---: | ---: |"]
    earlier = [(r["baseline"], r) for r in read_json(PILOT_RESULTS)["results"]]
    if HEURISTIC_RESULTS.exists():
        earlier += [("feedback_heuristic", r) for r in read_json(HEURISTIC_RESULTS)["results"]]
    table = {(r["task"], name): r for name, r in earlier}
    for name in ("aide_capped", "equal_allocation", "fixed_schedule", "budget_aware", "feedback_heuristic"):
        cells = []
        for t in TASKS:
            r = table.get((t, name))
            ok = r and (r.get("status") == "completed" or r.get("scoring") == "completed") and r.get("metrics")
            cells.append(fmt(t, r["metrics"]["test"][KEY[t]]) if ok else "N/A")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    mine = {r["task"]: r for r in results}
    lines.append("| **zebra** (amendment) | " + " | ".join(
        fmt(t, mine[t]["metrics"]["test"][KEY[t]]) if mine[t].get("scoring") == "completed" else "N/A" for t in TASKS) + " |")
    lines += ["", "## ZEBRA decisions and costs", "",
              "| Dataset | Explore / refine tokens | Drafts | Fallback | Controller tokens | Agent tokens | Attempts (completed/attempted) | Admission | Scoring |",
              "| --- | --- | :---: | :---: | ---: | ---: | --- | --- | --- |"]
    for t in TASKS:
        r = mine[t]
        split = r.get("allocation_tokens") or {}
        split_text = f"{split.get('explore', 0):,.0f} / {split.get('refine', 0):,.0f}" if split else "—"
        failed = [k for k, ok in r["admission"].items() if not ok]
        lines.append(f"| {t} | {split_text} | {r.get('num_drafts')} | {r.get('fallback')} | {r.get('controller_tokens')} | "
                     f"{r.get('agent_tokens')} | {r.get('completed_iterations')}/{r.get('attempted_iterations')} | "
                     f"{'all passed' if not failed else 'FAILED: ' + ', '.join(failed)} | {r['scoring']} |")
    lines += ["", "## Classification diagnostics (test)", "",
              "| Dataset | Accuracy | Balanced accuracy | Positive precision | Positive recall | Positive F1 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for t in ("credit_g", "kc1"):
        m = mine[t]["metrics"].get("test")
        if m:
            lines.append(f"| {t} | {m['accuracy']:.2%} | {m['balanced_accuracy']:.2%} | {m['positive_precision']:.2%} | "
                         f"{m['positive_recall']:.2%} | {m['positive_f1']:.4f} |")
    caveat = ("ZEBRA differs from the other policies in one AIDE setting (number of drafts), as documented in "
              "protocols/amendment_zebra_v1. KC1 caveats from midterm_v1 apply (majority reference 84.60%).")
    lines += ["", caveat, ""]
    (report / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/zebra_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/zebra_test_v1")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/zebra_test_v1")
    args = parser.parse_args()
    main(args.runs.resolve(), args.output.resolve(), args.report.resolve())
