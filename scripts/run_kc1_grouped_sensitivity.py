"""Retrain frozen KC1 programs on one predefined feature-grouped split.

This is a local sensitivity analysis, with no agent search or API calls.
"""

import argparse
import contextlib
import hashlib
import io
import json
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
from scipy.io import arff
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold

PROJECT = Path(__file__).resolve().parents[1]
POLICIES = ("aide_capped", "equal_allocation", "fixed_schedule", "budget_aware")
ORIGINAL = PROJECT / "runs/all_baselines_anthropic_50k_v2/evaluation/kc1"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def scores(y, pred, groups):
    sizes = pd.Series(groups).value_counts()
    weights = pd.Series(groups).map(1 / sizes).to_numpy()
    return {
        "rows": len(y),
        "positives": int(np.sum(y)),
        "predicted_positives": int(np.sum(pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "positive_precision": float(precision_score(y, pred, zero_division=0)),
        "positive_recall": float(recall_score(y, pred, zero_division=0)),
        "positive_f1": float(f1_score(y, pred, zero_division=0)),
        "feature_group_weighted_accuracy": float(
            accuracy_score(y, pred, sample_weight=weights)
        ),
        "confusion_matrix_false_true": confusion_matrix(
            y, pred, labels=[False, True]
        ).tolist(),
    }


def worker(source, workspace, destination, feature_file):
    """Model code sees train/validation only; evaluator supplies feature-only queries."""
    source, workspace, destination, feature_file = map(
        Path, (source, workspace, destination, feature_file)
    )
    os.chdir(workspace)
    X_test = pd.read_csv(feature_file)
    X_val = pd.read_csv(workspace / "input/validation.csv").drop(columns="defects")
    allowed = {
        str((workspace / "input" / name).resolve())
        for name in ("train.csv", "validation.csv")
    }
    reads, blocked = [], []

    def audit(event, args):
        if event == "socket.connect":
            blocked.append("network")
            raise PermissionError("Network disabled in local sensitivity run")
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
                        "Model attempted a CSV read outside train/validation"
                    )

    sys.addaudithook(audit)
    random.seed(42)
    np.random.seed(42)
    captured = io.StringIO()
    started = time.monotonic()
    result = {
        "source_sha256": digest(source),
        "model_csv_reads": reads,
        "blocked_accesses": blocked,
    }
    try:
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            namespace = runpy.run_path(
                str(source), run_name="__grouped_sensitivity_solution__"
            )
            for split, frame in (("validation", X_val), ("test", X_test)):
                pred = np.asarray(namespace["predict"](frame.copy()))
                if (
                    pred.ndim != 1
                    or len(pred) != len(frame)
                    or not set(pred.tolist()) <= {False, True}
                ):
                    raise ValueError(f"Invalid {split} predictions")
                np.save(
                    destination / f"{split}_predictions.npy",
                    pred.astype(bool),
                    allow_pickle=False,
                )
        result["status"] = "completed"
    except Exception as exc:  # noqa: BLE001 -- retain arbitrary frozen-program failures
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
    result["seconds"] = time.monotonic() - started
    (destination / "stdout.txt").write_text(captured.getvalue())
    write_json(destination / "execution.json", result)


def report(report_root, run_root, data_root, protocol, results):
    lines = [
        "# KC1 grouped-split sensitivity analysis",
        "",
        (
            "This is a local retraining experiment using the four frozen programs previously selected by the agents. "
            "There is no new agent search, schedule tuning, hyperparameter selection, or LLM spending. "
            "The policy names identify each program's origin; the allocation policies are not executed in this analysis."
        ),
        "",
        "## Protocol",
        "",
        (
            "Exact equality of all 21 predictor values defines a group; labels are excluded from group identity. "
            "All rows are retained, including conflicting-label groups. A single StratifiedGroupKFold partition "
            "with five folds, shuffle=True and random_state=42 was specified before fitting: fold 0 is test, "
            "fold 1 is validation, and folds 2–4 are training. No alternative partition was tried or selected using model scores."
        ),
        "",
        "| Split | Rows | Feature groups | Positive rows | Positive fraction |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for split, desc in protocol["splits"].items():
        lines.append(
            f"| {split} | {desc['rows']} | {desc['feature_groups']} | {desc['positives']} | {desc['positive_fraction']:.2%} |"
        )
    lines += [
        "",
        (
            "All source rows occur once, every pair of splits has zero shared feature groups, and all 20 conflicting-label groups are retained within single splits. "
            "Groups range up to 112 rows, so realized split sizes and class fractions are approximate. "
            "The protocol, row IDs, group IDs, source/code checksums, and data-file checksums were saved before training."
        ),
        "",
        (
            "The original saved source files were copied byte-for-byte and retain their original preprocessing, hyperparameters, and random_state=42. "
            "Each program executes with only grouped train.csv and validation.csv in its input directory. "
            "The evaluator supplies feature-only test queries to predict(X); labeled test data are not available to the solution during fitting. "
            "No refit on train plus validation is performed."
        ),
        "",
        "## Grouped test results",
        "",
        (
            "Rows represent frozen selected programs, rather than newly searched agent baselines. Positive means defective. "
            "Group-weighted accuracy gives each distinct feature pattern equal total weight."
        ),
        "",
        "| Program origin | Accuracy | Balanced accuracy | Positive precision | Positive recall | Positive F1 | Group-weighted accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        s = row["metrics"]["test"]
        lines.append(
            f"| {row['program_origin']} | {s['accuracy']:.2%} | {s['balanced_accuracy']:.2%} | {s['positive_precision']:.2%} | {s['positive_recall']:.2%} | {s['positive_f1']:.4f} | {s['feature_group_weighted_accuracy']:.2%} |"
        )
    by_origin = {row["program_origin"]: row for row in results}
    aware = by_origin["budget_aware"]["metrics"]["test"]
    equal = by_origin["equal_allocation"]["metrics"]["test"]
    aide = by_origin["aide_capped"]["metrics"]["test"]
    reference = by_origin["train_majority_reference"]["metrics"]["test"]
    lines += [
        "",
        "## Observations",
        "",
        (
            f"The budget-aware-origin program has the highest grouped test accuracy ({aware['accuracy']:.2%}), "
            f"ahead of the equal-allocation-origin program by {round((aware['accuracy'] - equal['accuracy']) * aware['rows'])} "
            "correct test prediction. This single-partition difference does not establish a policy advantage."
        ),
        "",
        (
            f"The AIDE-origin program has the highest positive recall ({aide['positive_recall']:.2%}), "
            f"balanced accuracy ({aide['balanced_accuracy']:.2%}), and positive F1 ({aide['positive_f1']:.4f}). "
            "The accuracy ranking therefore does not identify the best defect detector on every metric."
        ),
        "",
        (
            f"The majority reference already achieves {reference['accuracy']:.2%} accuracy; "
            f"the best raw accuracy improves on it by {100 * (aware['accuracy'] - reference['accuracy']):.2f} percentage points. "
            "All four programs miss most defective examples. Group-weighted accuracy is lower than row accuracy, "
            "showing that weighting repeated patterns changes the performance summary."
        ),
    ]
    lines += [
        "",
        "## Original versus grouped validation",
        "",
        (
            "These columns concern different cohorts and class distributions. Differences are descriptive sensitivity findings, "
            "not paired estimates of the causal effect of grouping. The grouped validation scores were not used to select programs or tune them."
        ),
        "",
        "| Program origin | Original validation accuracy | Grouped validation accuracy | Grouped validation balanced accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in results:
        if row["program_origin"] == "train_majority_reference":
            continue
        s = row["metrics"]["validation"]
        lines.append(
            f"| {row['program_origin']} | {row['original_validation_accuracy']:.2%} | {s['accuracy']:.2%} | {s['balanced_accuracy']:.2%} |"
        )
    lines += [
        "",
        "## Interpretation and limitations",
        "",
        (
            "The grouped split removes exact feature-pattern overlap between fitting and scoring data. "
            "Inspect the majority reference, class-sensitive metrics, and group-weighted scores alongside raw accuracy; "
            "different class proportions and repeated patterns can change their interpretation."
        ),
        "",
        (
            "This remains one grouped partition and one model seed. There are no repeated agent runs, confidence claims, "
            "or tests of statistical significance. The programs were originally selected using the original KC1 training/validation data; "
            "rows from those original roles can enter this new grouped test partition. Consequently, the new test is withheld from "
            "these retraining runs but is not an entirely fresh dataset independent of earlier program development. "
            "The original-to-grouped role cross-tab is recorded in protocol.json. "
            "This analysis supports robustness discussion and cannot establish a new ranking of allocation policies."
        ),
        "",
        (
            "Conflicting-label groups are retained rather than arbitrarily relabeled. Grouping handles overlap, not label ambiguity, "
            "unmeasured predictors, near duplicates, or the absence of reliable software-module identifiers. "
            "A full revised agent experiment would need to freeze this new protocol before search and reconsider relevant schedule-development evidence."
        ),
        "",
        "## Files and reproduction",
        "",
        f"- Prepared grouped splits: `{data_root.relative_to(PROJECT)}`.",
        f"- Frozen source copies, execution logs, prediction arrays, and labeled evaluator outputs: `{run_root.relative_to(PROJECT)}`.",
        "- [Protocol fixed before fitting](protocol.json).",
        "- [Structured results](results.json).",
        "",
        "Run from the project root; use fresh output paths to repeat:",
        "",
        "```sh",
        "uv run python scripts/run_kc1_grouped_sensitivity.py \\",
        "  --data-root prepared_data/kc1_grouped_sensitivity_reproduction \\",
        "  --run-root runs/kc1_grouped_sensitivity_reproduction \\",
        "  --report-root reports/kc1_grouped_sensitivity_reproduction",
        "```",
        "",
        "LLM calls: 0. New LLM tokens: 0. The sensitivity calculation incurs local CPU time only.",
    ]
    (report_root / "report.md").write_text("\n".join(lines) + "\n")


def main(data_root, run_root, report_root):
    for path in (data_root, run_root, report_root):
        if path.exists():
            raise FileExistsError(f"Choose a fresh output directory: {path}")
    raw_path = PROJECT / "Data/kc1.arff"
    raw, _ = arff.loadarff(raw_path)
    frame = pd.DataFrame(raw)
    frame["defects"] = frame.defects.map(lambda x: x.decode().lower() == "true")
    features = list(frame.columns.drop("defects"))
    groups = frame.groupby(features, sort=True, dropna=False).ngroup().to_numpy()
    y = frame.defects.to_numpy()
    assert not frame.isna().any().any()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_indices = [held for _, held in splitter.split(frame[features], y, groups)]
    indices = {
        "train": np.sort(np.concatenate(fold_indices[2:])),
        "validation": fold_indices[1],
        "test": fold_indices[0],
    }
    assert sorted(np.concatenate(list(indices.values())).tolist()) == list(
        range(len(frame))
    )
    pair_overlap = {}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        n = len(set(groups[indices[a]]) & set(groups[indices[b]]))
        pair_overlap[f"{a}/{b}"] = n
        assert n == 0
    original_manifest = json.loads(
        (PROJECT / "prepared_data/kc1/manifest.json").read_text()
    )
    assert digest(raw_path) == original_manifest["source_sha256"]
    for path in (data_root, run_root, report_root):
        path.mkdir(parents=True)
    (run_root / "sources").mkdir()
    protocol = {
        "experiment_type": "frozen_program_grouped_split_sensitivity",
        "source_sha256": digest(raw_path),
        "group_definition": "Exact full predictor tuple, excluding defects",
        "split_algorithm": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
        "fold_assignment": {"train": [2, 3, 4], "validation": [1], "test": [0]},
        "no_partition_search": True,
        "model_seed_in_frozen_sources": 42,
        "row_indices": {name: rows.tolist() for name, rows in indices.items()},
        "pairwise_feature_group_overlaps": pair_overlap,
        "splits": {},
        "frozen_programs": {},
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "uv_lock_sha256": digest(PROJECT / "uv.lock"),
            "blas_openmp_threads": 1,
        },
        "llm_calls": 0,
        "new_llm_tokens": 0,
        "test_limit": "New fitting excludes grouped test; program selection previously used original training/validation data.",
    }
    protocol["feature_groups"] = len(np.unique(groups))
    protocol["conflicting_label_feature_groups_retained"] = int(
        (
            frame.assign(feature_group=groups)
            .groupby("feature_group")
            .defects.nunique()
            > 1
        ).sum()
    )
    old_roles = np.empty(len(frame), dtype=object)
    new_roles = np.empty(len(frame), dtype=object)
    for split, rows in original_manifest["rows"].items():
        old_roles[rows] = split
    for split, rows in indices.items():
        assert len(np.unique(y[rows])) == 2
        frame.iloc[rows].to_csv(data_root / f"{split}.csv", index=False)
        new_roles[rows] = split
        protocol["splits"][split] = {
            "rows": len(rows),
            "feature_groups": len(set(groups[rows])),
            "positives": int(y[rows].sum()),
            "positive_fraction": float(y[rows].mean()),
            "csv_sha256": digest(data_root / f"{split}.csv"),
        }
    protocol["original_to_grouped_split_row_counts"] = pd.crosstab(
        pd.Series(old_roles, name="original"), pd.Series(new_roles, name="grouped")
    ).to_dict()
    pd.DataFrame(
        {
            "source_row": np.arange(len(frame)),
            "feature_group": groups,
            "original_split": old_roles,
            "grouped_split": new_roles,
            "defects": y,
        }
    ).to_csv(data_root / "row_assignments.csv", index=False)
    for policy in POLICIES:
        source = ORIGINAL / policy / "seed42/best_solution.py"
        copied = run_root / "sources" / f"{policy}.py"
        shutil.copyfile(source, copied)
        assert digest(source) == digest(copied)
        protocol["frozen_programs"][policy] = {
            "source": str(source.relative_to(PROJECT)),
            "sha256": digest(source),
        }
    # Protocol is persisted before any selected program is fitted or scored.
    write_json(report_root / "protocol.json", protocol)
    write_json(data_root / "manifest.json", protocol)
    print("FROZEN SPLIT", json.dumps(protocol["splits"]), flush=True)
    results = []
    majority = bool(y[indices["train"]].mean() > 0.5)
    for policy in POLICIES:
        destination = run_root / policy
        destination.mkdir()
        print(f"START {policy}", flush=True)
        with tempfile.TemporaryDirectory(prefix="kc1-grouped-") as tmp:
            workspace = Path(tmp)
            (workspace / "input").mkdir()
            (workspace / "working").mkdir()
            for name in ("train.csv", "validation.csv"):
                shutil.copyfile(data_root / name, workspace / "input" / name)
            source = workspace / "solution.py"
            shutil.copyfile(run_root / "sources" / f"{policy}.py", source)
            feature_file = destination / "evaluator_test_features.csv"
            frame.iloc[indices["test"]][features].to_csv(feature_file, index=False)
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
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    str(source),
                    str(workspace),
                    str(destination),
                    str(feature_file),
                ],
                check=False,
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
            (destination / "process_stderr.txt").write_text(proc.stderr)
        execution = json.loads((destination / "execution.json").read_text())
        if execution["status"] != "completed" or execution["blocked_accesses"]:
            raise RuntimeError(f"Frozen program failed: {policy}: {execution}")
        assert (
            execution["source_sha256"] == protocol["frozen_programs"][policy]["sha256"]
        )
        original = json.loads((ORIGINAL / policy / "seed42/result.json").read_text())
        row = {
            "program_origin": policy,
            "source_sha256": execution["source_sha256"],
            "original_validation_accuracy": original["best_validation_metric"],
            "local_execution_seconds": execution["seconds"],
            "metrics": {},
        }
        for split in ("validation", "test"):
            pred = np.load(destination / f"{split}_predictions.npy", allow_pickle=False)
            rows = indices[split]
            row["metrics"][split] = scores(y[rows], pred, groups[rows])
            pd.DataFrame(
                {
                    "source_row": rows,
                    "feature_group": groups[rows],
                    "actual_defects": y[rows],
                    "predicted_defects": pred,
                }
            ).to_csv(destination / f"{split}_scored_predictions.csv", index=False)
        results.append(row)
        write_json(destination / "result.json", row)
        write_json(
            report_root / "results.json",
            {"protocol": "protocol.json", "results": results},
        )
        print(f"DONE {policy}: {json.dumps(row['metrics']['test'])}", flush=True)
    reference = {"program_origin": "train_majority_reference", "metrics": {}}
    for split in ("validation", "test"):
        rows = indices[split]
        reference["metrics"][split] = scores(
            y[rows], np.full(len(rows), majority), groups[rows]
        )
    results.append(reference)
    write_json(
        report_root / "results.json",
        {
            "protocol": "protocol.json",
            "llm_calls": 0,
            "new_llm_tokens": 0,
            "results": results,
        },
    )
    report(report_root, run_root, data_root, protocol, results)
    assert all(
        digest(ORIGINAL / policy / "seed42/best_solution.py")
        == protocol["frozen_programs"][policy]["sha256"]
        for policy in POLICIES
    )
    print(f"REPORT {report_root / 'report.md'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=4)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT / "prepared_data/kc1_grouped_sensitivity",
    )
    parser.add_argument(
        "--run-root", type=Path, default=PROJECT / "runs/kc1_grouped_sensitivity"
    )
    parser.add_argument(
        "--report-root", type=Path, default=PROJECT / "reports/kc1_grouped_sensitivity"
    )
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
    else:
        main(
            args.data_root.resolve(),
            args.run_root.resolve(),
            args.report_root.resolve(),
        )
