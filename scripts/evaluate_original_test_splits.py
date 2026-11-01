"""Independently score the 12 validation-selected pilot programs on original test splits.

Only local fitting and scoring occur. Selection and evaluation inputs are fixed
in an evaluation plan before any selected program is run.
"""

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import platform
import random
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "runs/all_baselines_anthropic_50k_v2"
POLICIES = ("aide_capped", "equal_allocation", "fixed_schedule", "budget_aware")
TASKS = ("california_housing", "credit_g", "kc1")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def select_by_validation(nodes, maximize):
    eligible = [
        node
        for node in nodes
        if not node["is_buggy"]
        and isinstance(node.get("metric"), (int, float))
        and math.isfinite(node["metric"])
    ]
    require(
        bool(eligible), "No completed nonbuggy node with a finite validation metric"
    )
    # Python max returns the first tied item, matching the pinned Journal implementation.
    return max(
        eligible, key=lambda node: node["metric"] if maximize else -node["metric"]
    )


def score_predictions(task, truth, predictions):
    y, pred = np.asarray(truth), np.asarray(predictions)
    require(
        pred.ndim == 1 and len(pred) == len(y),
        "Prediction shape violates predict(X) contract",
    )
    if task == "california_housing":
        require(np.isfinite(pred).all(), "Nonfinite regression predictions")
        return {
            "rows": len(y),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "units": "$100,000",
        }
    positive = "bad" if task == "credit_g" else True
    allowed = {"good", "bad"} if task == "credit_g" else {False, True}
    require(
        set(pred.tolist()) <= allowed and set(y.tolist()) <= allowed,
        "Unexpected classification labels",
    )
    y_pos, p_pos = y == positive, pred == positive
    return {
        "rows": len(y),
        "positive_label": positive,
        "positives": int(y_pos.sum()),
        "predicted_positives": int(p_pos.sum()),
        "correct": int((y == pred).sum()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_pos, p_pos)),
        "positive_precision": float(precision_score(y_pos, p_pos, zero_division=0)),
        "positive_recall": float(recall_score(y_pos, p_pos, zero_division=0)),
        "positive_f1": float(f1_score(y_pos, p_pos, zero_division=0)),
        "confusion_matrix_negative_positive": confusion_matrix(
            y_pos, p_pos, labels=[False, True]
        ).tolist(),
    }


def worker(source, workspace, destination, feature_file, target):
    source, workspace, destination, feature_file = map(
        Path, (source, workspace, destination, feature_file)
    )
    os.chdir(workspace)
    # Evaluator reads feature-only test queries; test labels never enter this worker.
    X_test = pd.read_csv(feature_file)
    require(target not in X_test.columns, "Target column present in test queries")
    X_val = pd.read_csv(workspace / "input/validation.csv").drop(columns=target)
    allowed = {
        str((workspace / "input" / name).resolve())
        for name in ("train.csv", "validation.csv")
    }
    reads, blocked = [], []

    def audit(event, args):
        if event == "socket.connect":
            blocked.append("network")
            raise PermissionError("No network in local test evaluation")
        if event == "open" and isinstance(args[0], (str, os.PathLike)):
            path, mode, flags = Path(args[0]), args[1], args[2]
            writing = (
                isinstance(mode, str) and any(c in mode for c in "wax+")
            ) or bool(flags & (os.O_WRONLY | os.O_RDWR))
            if path.suffix.lower() == ".csv" and not writing:
                resolved = str(path.resolve())
                reads.append(resolved)
                if resolved not in allowed:
                    blocked.append(resolved)
                    raise PermissionError(
                        "Selected program attempted a CSV read outside train/validation"
                    )

    sys.addaudithook(audit)
    random.seed(42)
    np.random.seed(42)
    captured, started = io.StringIO(), time.monotonic()
    execution = {
        "source_sha256": digest(source),
        "model_csv_reads": reads,
        "blocked_accesses": blocked,
    }
    try:
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            namespace = runpy.run_path(
                str(source), run_name="__original_test_solution__"
            )
            for split, frame in (("validation", X_val), ("test", X_test)):
                pred = np.asarray(namespace["predict"](frame.copy()))
                require(
                    pred.ndim == 1 and len(pred) == len(frame),
                    "Invalid prediction shape",
                )
                if pred.dtype.kind == "O":
                    pred = pred.astype(str)
                np.save(
                    destination / f"{split}_predictions.npy", pred, allow_pickle=False
                )
        execution["status"] = "completed"
    except Exception as exc:  # noqa: BLE001 -- retain frozen-program failures, never replace a solution
        execution.update(status="error", error=f"{type(exc).__name__}: {exc}")
    execution["seconds"] = time.monotonic() - started
    (destination / "stdout.txt").write_text(captured.getvalue())
    write_json(destination / "execution.json", execution)


def write_report(report_root, results, references):
    lines = [
        "# Independent original-split test evaluation",
        "",
        (
            "The 12 existing pilot runs each contribute their previously validation-selected solution. "
            "Selection was checked from completed, nonbuggy journal nodes using only the saved validation metric and direction, "
            "with first-node tie breaking. All selected sources, journal/result hashes, split hashes, reference rules, "
            "and scoring code were fixed in evaluation_plan.json before any selected program was executed for this evaluation."
        ),
        "",
        (
            "Each byte-identical selected program is locally refitted on the original training data with its original seed and hyperparameters. "
            "Its input directory contains only train.csv and validation.csv. A local evaluator supplies feature-only test queries "
            "to predict(X) and holds the test labels outside the model worker. There is no train-plus-validation refit, "
            "test-guided program selection, repair, hyperparameter change, or agent search. No LLM calls were made."
        ),
        "",
        "## Primary metrics",
        "",
        (
            "Housing values are RMSE in units of $100,000 (lower is better); classification values are label accuracy (higher is better). "
            "Validation scores below are independently recomputed during this replay, rather than extracted by an LLM."
        ),
        "",
        "| Dataset | Policy | Validation | Test | Test rows | Status |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in results:
        if row["status"] != "completed":
            lines.append(
                f"| {row['task']} | {row['baseline']} | — | — | — | {row['status']} |"
            )
            continue
        key = "rmse" if row["task"] == "california_housing" else "accuracy"
        val, test = row["metrics"]["validation"][key], row["metrics"]["test"][key]
        fmt = (
            (lambda value: f"{value:.6f}")
            if key == "rmse"
            else (lambda value: f"{value:.2%}")
        )
        lines.append(
            f"| {row['task']} | {row['baseline']} | {fmt(val)} | {fmt(test)} | {row['metrics']['test']['rows']} | completed |"
        )
    lines += [
        "",
        "## Classification test diagnostics",
        "",
        "Positive class is bad credit for Credit G and defective=True for KC1. F1 is on a 0–1 scale.",
        "",
        "| Dataset | Policy/reference | Accuracy | Balanced accuracy | Positive precision | Positive recall | Positive F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results + references:
        if row["task"] == "california_housing" or row["status"] != "completed":
            continue
        metric = row["metrics"]["test"]
        lines.append(
            f"| {row['task']} | {row['baseline']} | {metric['accuracy']:.2%} | {metric['balanced_accuracy']:.2%} | {metric['positive_precision']:.2%} | {metric['positive_recall']:.2%} | {metric['positive_f1']:.4f} |"
        )
    lines += ["", "## Training-only references", ""]
    for row in references:
        metric = row["metrics"]["test"]
        key = "rmse" if row["task"] == "california_housing" else "accuracy"
        lines.append(
            f"- {row['task']}: {row['baseline']}; test {key} = {metric[key]:.6f}."
        )
    lines += [
        "",
        "## Interpretation and limitations",
        "",
        (
            "This completes local test scoring for the original single-seed agent pilot. These are original-split test scores "
            "for validation-selected programs, not repeated agent evaluations or evidence of statistical significance. "
            "The recorded generation token cost belongs to the original agent runs; the local fitting/scoring adds zero LLM tokens."
        ),
        "",
        (
            "KC1's original test split has 213/422 feature patterns at the row level matching training (213 matching rows), "
            "so it measures the original row-split setting rather than generalization exclusively to new feature patterns. "
            "Compare the separately reported grouped sensitivity analysis without pooling cohorts or treating differences as causal effects. "
            "Original test labels were previously inspected for dataset quality, and the same source dataset was used in grouped sensitivity; "
            "the test was excluded from the original agents' workspaces but the project dataset is not wholly untouched by prior analysis."
        ),
        "",
        (
            "Known code-audit caveats remain: budget-aware Housing fails on missing query coordinates, fixed-schedule Housing "
            "has an internal early-stopping/encoding concern, and three programs have dormant optional test-file branches. "
            "No such branch can read input/test.csv in these fitting workspaces because that file is absent. "
            "The selected programs are evaluated as originally generated, and future repairs require a separately named variant."
        ),
        "",
        "## Artifacts and reproduction",
        "",
        "- [Pre-scoring plan](evaluation_plan.json)",
        "- [Structured metrics](results.json)",
        "- Frozen source copies, execution logs, predictions, and scored row IDs are under runs/original_test_evaluation_v1.",
        "",
        "```sh",
        "uv run python scripts/evaluate_original_test_splits.py \\",
        "  --run-root runs/original_test_evaluation_reproduction \\",
        "  --report-root reports/original_test_evaluation_reproduction",
        "```",
        "",
        (
            "Use fresh output paths. No existing test result is replaced automatically; failed cells are retained with N/A metrics. "
            "All output comparisons must retain the same frozen selected source and original splits. LLM calls: 0."
        ),
    ]
    (report_root / "report.md").write_text("\n".join(lines) + "\n")


def main(run_root, report_root):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.freeze_experiment_protocol import check_result, verify

    frozen = ROOT / "protocols/midterm_v1"
    conformance = verify(frozen)
    require(
        not run_root.exists() and not report_root.exists(),
        "Use fresh output directories; no automatic evaluation restart",
    )
    plan = {
        "scope": "Independent evaluator for original pilot validation-selected programs; one original evaluation seed",
        "frozen_protocol": conformance,
        "protocol_inventory_sha256": digest(frozen / "checksums.json"),
        "evaluator_sha256": digest(Path(__file__)),
        "seed": 42,
        "selection": "best finite saved validation metric among completed nonbuggy nodes; first tie; confirm existing selected source",
        "fit": "original train only; original validation available; no train+validation refit",
        "metrics": {
            "california_housing": ["rmse"],
            "classification": [
                "accuracy",
                "balanced_accuracy",
                "positive_precision",
                "positive_recall",
                "positive_f1",
                "confusion_matrix_negative_positive",
            ],
        },
        "positive_labels": {"credit_g": "bad", "kc1": True},
        "references": {
            "california_housing": "training mean target",
            "classification": "training majority label; lexical label breaks ties",
        },
        "failure_handling": "report failure/N/A; no program substitution, no automatic retraining retry",
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "blas_openmp_threads": 1,
        },
        "llm_calls": 0,
        "new_llm_tokens": 0,
        "cells": [],
    }
    for task in TASKS:
        folder = ROOT / "prepared_data" / task
        manifest = read_json(folder / "manifest.json")
        for policy in POLICIES:
            original = PILOT / "evaluation" / task / policy / "seed42"
            admission = check_result(frozen, original / "result.json")
            require(admission["accounting_and_config_eligible"], str(admission))
            saved = read_json(original / "result.json")
            selected = select_by_validation(
                read_json(original / "journal.json"), manifest["maximize"]
            )
            require(
                selected["code"] == (original / "best_solution.py").read_text(),
                f"Validation selection/source mismatch: {task}/{policy}",
            )
            require(
                selected["metric"] == saved["best_validation_metric"],
                "Selected validation metric mismatch",
            )
            audit_pred = (
                ROOT
                / "reports/selected_solution_audit"
                / task
                / policy
                / "original/validation_predictions.npy"
            )
            require(
                audit_pred.exists(), "Independent validation-audit predictions missing"
            )
            plan["cells"].append(
                {
                    "task": task,
                    "baseline": policy,
                    "selected_node_id": selected["id"],
                    "saved_validation_metric": selected["metric"],
                    "primary_metric": manifest["metric"],
                    "source": str((original / "best_solution.py").relative_to(ROOT)),
                    "source_sha256": digest(original / "best_solution.py"),
                    "journal_sha256": digest(original / "journal.json"),
                    "saved_result_sha256": digest(original / "result.json"),
                    "manifest_sha256": digest(folder / "manifest.json"),
                    "input_sha256": {
                        split: digest(folder / f"{split}.csv")
                        for split in ("train", "validation", "test")
                    },
                    "validation_audit_prediction_sha256": digest(audit_pred),
                    "original_agent_tokens": saved["tokens_used"],
                }
            )
    run_root.mkdir(parents=True)
    report_root.mkdir(parents=True)
    for cell in plan["cells"]:
        destination = run_root / cell["task"] / cell["baseline"]
        destination.mkdir(parents=True)
        shutil.copyfile(ROOT / cell["source"], destination / "selected_solution.py")
        require(
            digest(destination / "selected_solution.py") == cell["source_sha256"],
            "Snapshot copy mismatch",
        )
    write_json(report_root / "evaluation_plan.json", plan)
    results, references = [], []
    for cell in plan["cells"]:
        task, policy = cell["task"], cell["baseline"]
        folder = ROOT / "prepared_data" / task
        manifest = read_json(folder / "manifest.json")
        target = manifest["target"]
        destination = run_root / task / policy
        validation, test = (
            pd.read_csv(folder / "validation.csv"),
            pd.read_csv(folder / "test.csv"),
        )
        feature_file = destination / "evaluator_test_features.csv"
        test.drop(columns=target).to_csv(feature_file, index=False)
        row = {**cell, "status": "error", "metrics": {}}
        print(f"START {task}/{policy}", flush=True)
        with tempfile.TemporaryDirectory(prefix="original-test-") as tmp:
            workspace = Path(tmp)
            (workspace / "input").mkdir()
            (workspace / "working").mkdir()
            for split in ("train", "validation"):
                shutil.copyfile(
                    folder / f"{split}.csv", workspace / "input" / f"{split}.csv"
                )
            source = workspace / "solution.py"
            shutil.copyfile(destination / "selected_solution.py", source)
            env = {
                key: value
                for key, value in os.environ.items()
                if key
                not in (
                    "ANTHROPIC_API_KEY",
                    "OPENAI_API_KEY",
                    "GOOGLE_API_KEY",
                    "GEMINI_API_KEY",
                )
            }
            env.update(
                OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
            )
            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        str(source),
                        str(workspace),
                        str(destination),
                        str(feature_file),
                        target,
                    ],
                    check=False,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                (destination / "process_stderr.txt").write_text(proc.stderr)
                execution = read_json(destination / "execution.json")
                require(
                    proc.returncode == 0 and execution["status"] == "completed",
                    f"Worker failed: {execution}",
                )
                require(
                    not execution["blocked_accesses"], "Prohibited access attempted"
                )
                require(
                    execution["source_sha256"] == cell["source_sha256"],
                    "Executed source differs",
                )
                val_pred = np.load(
                    destination / "validation_predictions.npy", allow_pickle=False
                )
                previous = np.load(
                    ROOT
                    / "reports/selected_solution_audit"
                    / task
                    / policy
                    / "original/validation_predictions.npy",
                    allow_pickle=False,
                )
                invariant = (
                    np.allclose(val_pred, previous, rtol=1e-10, atol=1e-10)
                    if task == "california_housing"
                    else np.array_equal(val_pred, previous)
                )
                require(
                    bool(invariant),
                    "Validation replay differs from independent audit; test metrics withheld",
                )
                row.update(
                    status="completed",
                    validation_replay_matches_audit=True,
                    local_execution_seconds=execution["seconds"],
                )
                for split, frame in (("validation", validation), ("test", test)):
                    pred = np.load(
                        destination / f"{split}_predictions.npy", allow_pickle=False
                    )
                    row["metrics"][split] = score_predictions(task, frame[target], pred)
                    pd.DataFrame(
                        {
                            "source_row": manifest["rows"][split],
                            "actual": frame[target],
                            "predicted": pred,
                        }
                    ).to_csv(
                        destination / f"{split}_scored_predictions.csv", index=False
                    )
            except Exception as exc:  # noqa: BLE001 -- retain and report every failed cell without retry
                row.update(
                    status="error", error=f"{type(exc).__name__}: {exc}", metrics={}
                )
        results.append(row)
        write_json(destination / "result.json", row)
        write_json(
            report_root / "results.json",
            {
                "llm_calls": 0,
                "new_llm_tokens": 0,
                "results": results,
                "references": references,
            },
        )
        print(
            f"DONE {task}/{policy}: {row['status']} {row['metrics'].get('test', row.get('error'))}",
            flush=True,
        )
    for task in TASKS:
        folder = ROOT / "prepared_data" / task
        manifest = read_json(folder / "manifest.json")
        target = manifest["target"]
        train = pd.read_csv(folder / "train.csv")
        if task == "california_housing":
            value, name = float(train[target].mean()), "training_mean_reference"
        else:
            counts = train[target].value_counts()
            value = min(counts[counts == counts.max()].index.tolist())
            name = "training_majority_reference"
        row = {"task": task, "baseline": name, "status": "completed", "metrics": {}}
        for split in ("validation", "test"):
            truth = pd.read_csv(folder / f"{split}.csv")[target]
            row["metrics"][split] = score_predictions(
                task, truth, np.full(len(truth), value)
            )
        references.append(row)
    write_json(
        report_root / "results.json",
        {
            "llm_calls": 0,
            "new_llm_tokens": 0,
            "evaluation_plan_sha256": digest(report_root / "evaluation_plan.json"),
            "results": results,
            "references": references,
        },
    )
    write_report(report_root, results, references)
    verify(frozen)
    print(f"REPORT {report_root / 'report.md'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=5)
    parser.add_argument(
        "--run-root", type=Path, default=ROOT / "runs/original_test_evaluation_v1"
    )
    parser.add_argument(
        "--report-root", type=Path, default=ROOT / "reports/original_test_evaluation_v1"
    )
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
    else:
        main(args.run_root.resolve(), args.report_root.resolve())
