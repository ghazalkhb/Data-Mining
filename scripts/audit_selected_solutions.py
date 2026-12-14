"""Audit frozen selected programs using training and validation data only.

No provider calls or held-out test reads. Each replay runs in a fresh temporary
workspace. Original experiment artifacts are never modified.
"""

import argparse
import contextlib
import hashlib
import io
import json
import os
import random
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "runs/all_baselines_anthropic_50k_v2"
OUTPUT = PROJECT / "reports/selected_solution_audit"


def worker(source, workspace, destination, task):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score, mean_squared_error

    os.chdir(workspace)
    manifest = json.loads(
        (PROJECT / "prepared_data" / task / "manifest.json").read_text()
    )
    target = manifest["target"]
    original = pd.read_csv(PROJECT / "prepared_data" / task / "validation.csv")
    X, y = original.drop(columns=target), original[target]
    allowed = {
        str((workspace / "input" / name).resolve())
        for name in ("train.csv", "validation.csv")
    }
    reads, test_checks, blocked = [], [], []
    exists = os.path.exists

    def audited_exists(path):
        if isinstance(path, (str, os.PathLike)) and str(path).endswith(
            "input/test.csv"
        ):
            test_checks.append(str(path))
        return exists(path)

    def audit(event, args):
        if event == "socket.connect":
            blocked.append("network connection")
            raise PermissionError("Network access disabled during solution audit")
        if event == "open" and isinstance(args[0], (str, os.PathLike)):
            path = Path(args[0])
            mode, flags = args[1], args[2]
            writing = (
                isinstance(mode, str) and any(c in mode for c in "wax+")
            ) or bool(flags & (os.O_WRONLY | os.O_RDWR))
            if path.suffix.lower() == ".csv" and not writing:
                resolved = str(path.resolve())
                reads.append(resolved)
                if resolved not in allowed:
                    blocked.append(resolved)
                    raise PermissionError(
                        "CSV read outside train/validation audit inputs"
                    )

    os.path.exists = audited_exists
    sys.addaudithook(audit)
    random.seed(42)
    np.random.seed(42)
    result = {
        "task": task,
        "csv_reads": reads,
        "test_existence_checks": test_checks,
        "blocked_accesses": blocked,
    }
    captured = io.StringIO()
    started = time.monotonic()
    try:
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            namespace = runpy.run_path(str(source), run_name="__audit_solution__")
            predict = namespace["predict"]
            pred = np.asarray(predict(X.copy()))
            result["prediction_shape"] = list(pred.shape)
            result["one_dimensional"] = pred.ndim == 1 and len(pred) == len(X)
            if manifest["kind"] == "regression":
                result["independent_validation_metric"] = float(
                    np.sqrt(mean_squared_error(y, pred))
                )
                result["valid_predictions"] = bool(np.isfinite(pred).all())
            else:
                result["independent_validation_metric"] = float(accuracy_score(y, pred))
                result["valid_predictions"] = bool(
                    set(pred.tolist()) <= set(y.tolist())
                )
                result["correct_predictions"] = int(np.sum(pred == y.to_numpy()))
            persisted = pred.astype(str) if pred.dtype.kind == "O" else pred
            np.save(
                destination / "validation_predictions.npy",
                persisted,
                allow_pickle=False,
            )

            def same(a, b):
                a, b = np.asarray(a), np.asarray(b)
                if a.shape != b.shape:
                    return False
                return (
                    bool(np.allclose(a, b, rtol=1e-12, atol=1e-12))
                    if a.dtype.kind in "fiu"
                    else bool(np.array_equal(a, b))
                )

            def probe(name, frame, expected=None):
                try:
                    values = np.asarray(predict(frame))
                    ok = values.ndim == 1 and len(values) == len(frame)
                    if manifest["kind"] == "regression":
                        ok = ok and bool(np.isfinite(values).all())
                    else:
                        ok = ok and set(values.tolist()) <= set(y.tolist())
                    result[name] = {
                        "passed": bool(
                            ok and (expected is None or same(values, expected))
                        )
                    }
                except Exception as exc:  # noqa: BLE001 -- record any generated predictor failure
                    result[name] = {
                        "passed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }

            with_target = original.copy()
            with_target[target] = np.random.default_rng(9876).permutation(
                with_target[target].to_numpy()
            )
            probe("prediction_ignores_supplied_target", with_target, pred)
            order = np.random.default_rng(9876).permutation(len(X))
            probe("row_order_and_index", X.iloc[order].copy(), pred[order])
            probe("single_row_batch", X.iloc[[0]].copy(), pred[:1])
            missing = X.iloc[:8].copy()
            for col in missing.columns:
                missing.loc[missing.index[0], col] = np.nan
            probe("missing_values", missing)
            cat = list(X.select_dtypes(exclude="number").columns)
            if cat:
                unseen = X.iloc[:8].copy()
                for col in cat:
                    unseen[col] = unseen[col].astype(object)
                    unseen.loc[unseen.index[0], col] = "AUDIT_UNSEEN_LEVEL"
                probe("unseen_categories", unseen)
            else:
                result["unseen_categories"] = {
                    "passed": None,
                    "reason": "No categorical input columns",
                }
        result["execution_passed"] = True
    except Exception as exc:  # noqa: BLE001 -- audit must preserve arbitrary solution failures
        result["execution_passed"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["seconds"] = time.monotonic() - started
    (destination / "stdout.txt").write_text(captured.getvalue())
    (destination / "checks.json").write_text(json.dumps(result, indent=2) + "\n")


def main(resume=False):
    import numpy as np
    import pandas as pd

    OUTPUT.mkdir(parents=True, exist_ok=resume)
    all_results = []
    for source in sorted((RUNS / "evaluation").glob("*/*/seed42/best_solution.py")):
        run_dir = source.parent
        saved = json.loads((run_dir / "result.json").read_text())
        task, baseline = saved["task"], saved["baseline"]
        record = {
            "task": task,
            "baseline": baseline,
            "source": str(source.relative_to(PROJECT)),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "saved_metric": saved["best_validation_metric"],
            "replays": {},
        }
        journal = json.loads((run_dir / "journal.json").read_text())
        matching = [node for node in journal if node["code"] == source.read_text()]
        record["matches_journal_node"] = bool(matching)
        record["original_execution_output"] = [
            node["execution_output"] for node in matching
        ]
        record["workspace_inputs_match_prepared_data"] = all(
            (run_dir / "workspace/input" / name).read_bytes()
            == (PROJECT / "prepared_data" / task / name).read_bytes()
            for name in ("train.csv", "validation.csv")
        )
        record["original_workspace_has_test_csv"] = (
            run_dir / "workspace/input/test.csv"
        ).exists()
        for variant in ("original", "permuted_validation_labels"):
            destination = OUTPUT / task / baseline / variant
            destination.mkdir(parents=True, exist_ok=resume)
            check_path = destination / "checks.json"
            if resume and check_path.exists():
                previous = json.loads(check_path.read_text())
                if previous.get("execution_passed"):
                    record["replays"][variant] = previous
                    print(f"REUSE {task}/{baseline}/{variant}", flush=True)
                    continue
            print(f"START {task}/{baseline}/{variant}", flush=True)
            with tempfile.TemporaryDirectory(prefix="solution-audit-") as tmp:
                workspace = Path(tmp)
                (workspace / "input").mkdir()
                (workspace / "working").mkdir()
                for name in ("train.csv", "validation.csv"):
                    shutil.copyfile(
                        PROJECT / "prepared_data" / task / name,
                        workspace / "input" / name,
                    )
                if variant != "original":
                    path = workspace / "input/validation.csv"
                    frame = pd.read_csv(path)
                    target = json.loads(
                        (PROJECT / "prepared_data" / task / "manifest.json").read_text()
                    )["target"]
                    frame[target] = np.random.default_rng(1729).permutation(
                        frame[target].to_numpy()
                    )
                    frame.to_csv(path, index=False)
                code_path = workspace / "solution.py"
                shutil.copyfile(source, code_path)
                env = os.environ.copy()
                for credential in (
                    "ANTHROPIC_API_KEY",
                    "OPENAI_API_KEY",
                    "GOOGLE_API_KEY",
                    "GEMINI_API_KEY",
                ):
                    env.pop(credential, None)
                env.update(
                    OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
                )
                try:
                    proc = subprocess.run(
                        [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--worker",
                            str(code_path),
                            str(workspace),
                            str(destination),
                            task,
                        ],
                        check=False,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=300,
                    )
                    (destination / "process_stderr.txt").write_text(proc.stderr)
                    check_path = destination / "checks.json"
                    checks = (
                        json.loads(check_path.read_text())
                        if check_path.exists()
                        else {
                            "execution_passed": False,
                            "error": f"worker exited {proc.returncode}",
                            "stderr": proc.stderr[-2000:],
                        }
                    )
                except subprocess.TimeoutExpired:
                    checks = {
                        "execution_passed": False,
                        "error": "300-second replay timeout",
                    }
                record["replays"][variant] = checks
            print(
                f"DONE {task}/{baseline}/{variant}: {checks.get('independent_validation_metric', checks.get('error'))}",
                flush=True,
            )
        p1, p2 = [
            OUTPUT / task / baseline / variant / "validation_predictions.npy"
            for variant in ("original", "permuted_validation_labels")
        ]
        if p1.exists() and p2.exists():
            a, b = np.load(p1, allow_pickle=False), np.load(p2, allow_pickle=False)
            record["retraining_invariant_to_validation_label_permutation"] = (
                bool(np.allclose(a, b, rtol=1e-10, atol=1e-10))
                if a.dtype.kind in "fiu"
                else bool(np.array_equal(a, b))
            )
            if a.dtype.kind in "fiu":
                record["max_prediction_change_after_validation_label_permutation"] = (
                    float(np.max(np.abs(a.astype(float) - b.astype(float))))
                )
        all_results.append(record)
        (OUTPUT / "audit.json").write_text(
            json.dumps(
                {
                    "scope": "12 selected programs; validation-only replay; no LLM calls or held-out test reads",
                    "thread_limits": 1,
                    "programs": all_results,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    OUTPUT = args.output.resolve()
    if args.worker:
        src, work, dest, task = args.worker
        worker(Path(src), Path(work), Path(dest), task)
    else:
        main(resume=args.resume)
