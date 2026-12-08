"""Independently score the budget100k_v1 runs (B5, B6, B7 at 100,000 tokens) on the original test splits.

Frozen before any paid run under amendment budget100k_v1. Local only; no LLM calls;
API keys are removed from the environment of every subprocess.

- B5 (feedback_heuristic) and B6 (zebra): the selected AIDE solution is run in the
  unchanged isolated worker of scripts/evaluate_original_test_splits.py and scored
  with its unchanged score_predictions.
- B7 (sela): the selected node's code is replayed with the unchanged replay worker of
  sela_baseline/evaluate.py (run with the SELA Python, as for sela_v2) and scored
  with the same score_predictions.

A cell is scored only if it passes admission: amendment config (B6: only
search.num_drafts may differ, and it must equal ZEBRA's recorded choice), seed 42,
evaluation role, frozen splits, exact usage, every ledger reconciles, and all tokens
charged (B6: controller + agent) are at most 100,000. Missing or failed cells are
reported, never retried or substituted.

    uv run python scripts/evaluate_budget100k_test.py --runs runs/budget100k_v1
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

from scripts.evaluate_original_test_splits import (  # noqa: E402
    TASKS,
    digest,
    read_json,
    require,
    score_predictions,
    select_by_validation,
    write_json,
)

FROZEN_EVALUATOR = ROOT / "scripts/evaluate_original_test_splits.py"
SELA_EVALUATOR = ROOT / "sela_baseline/evaluate.py"
AMENDMENT = ROOT / "protocols/amendment_budget100k_v1"
CONFIG = AMENDMENT / "agent_config.json"
BUDGET = 100_000
METHODS = ("feedback_heuristic", "zebra", "sela")
LABEL = {"feedback_heuristic": "B5 feedback heuristic", "zebra": "B6 ZEBRA", "sela": "B7 SELA"}
EARLIER_50K = {"feedback_heuristic": ROOT / "reports/feedback_heuristic_test_v1/results.json",
               "zebra": ROOT / "reports/zebra_test_v1/results.json",
               "sela": ROOT / "reports/sela_test_v2/results.json"}
SECRET_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY")
KEY = {"california_housing": "rmse", "credit_g": "accuracy", "kc1": "accuracy"}


def clean_env():
    env = {k: v for k, v in os.environ.items() if k not in SECRET_KEYS}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(ROOT))
    return env


def ledger(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def cell_dir(runs, method, task):
    return runs / "evaluation" / task / method / "seed42"


# ---------------------------------------------------------------- B5 and B6 (AIDE)

def admit_aide(method, task, run_dir):
    saved, config = read_json(run_dir / "result.json"), read_json(run_dir / "config.json")
    expected = copy.deepcopy(read_json(CONFIG))
    events = ledger(run_dir / "tokens.jsonl")
    row = {"agent_tokens": saved["tokens_used"], "attempted_iterations": saved.get("attempted_iterations"),
           "completed_iterations": saved.get("completed_iterations"), "status": saved["status"],
           "error": saved.get("error"), "saved_validation_metric": saved["best_validation_metric"]}
    controller_tokens = 0
    checks = {}
    if method == "zebra":
        side = run_dir.with_name("seed42_zebra")
        summary = read_json(side / "zebra_summary.json")
        controller = ledger(side / "controller_tokens.jsonl")
        controller_tokens = sum(e["charged_tokens"] for e in controller)
        expected["search"]["num_drafts"] = summary["num_drafts"]
        checks["controller_usage_exact"] = all(e["usage_known"] for e in controller)
        checks["controller_ledger_reconciles"] = controller_tokens == summary["controller"]["controller_tokens"]
        checks["run_budget_100k"] = summary["run_budget"] == BUDGET
        row.update(num_drafts=summary["num_drafts"], fallback=summary["controller"].get("fallback"),
                   allocation_tokens=summary.get("allocation_tokens"))
    checks.update({
        "baseline_task": saved["baseline"] == method and saved["task"] == task,
        "role_seed": saved["role"] == "evaluation" and saved["seed"] == 42,
        "amendment_config": config == expected,
        "split_manifest": saved["split_manifest_sha256"] == digest(ROOT / "prepared_data" / task / "manifest.json"),
        "usage_exact": saved["usage_exact"] is True,
        "agent_ledger_reconciles": sum(e["charged_tokens"] for e in events) == saved["tokens_used"],
        "total_within_100k": saved["total_tokens"] <= BUDGET and saved["tokens_used"] + controller_tokens <= BUDGET,
    })
    row.update(controller_tokens=controller_tokens, total_tokens_charged=saved["tokens_used"] + controller_tokens)
    return saved, checks, row


def score_aide(task, run_dir, destination, row):
    manifest = read_json(ROOT / "prepared_data" / task / "manifest.json")
    selected = select_by_validation(read_json(run_dir / "journal.json"), manifest["maximize"])
    require(selected["code"] == (run_dir / "best_solution.py").read_text(), f"selection/source mismatch: {task}")
    require(selected["metric"] == row["saved_validation_metric"], f"validation metric mismatch: {task}")
    source_sha = digest(run_dir / "best_solution.py")
    folder, target = ROOT / "prepared_data" / task, manifest["target"]
    destination.mkdir(parents=True)
    shutil.copyfile(run_dir / "best_solution.py", destination / "selected_solution.py")
    validation, test = pd.read_csv(folder / "validation.csv"), pd.read_csv(folder / "test.csv")
    feature_file = destination / "evaluator_test_features.csv"
    test.drop(columns=target).to_csv(feature_file, index=False)
    with tempfile.TemporaryDirectory(prefix="budget100k-test-") as tmp:
        workspace = Path(tmp)
        (workspace / "input").mkdir()
        (workspace / "working").mkdir()
        for split in ("train", "validation"):
            shutil.copyfile(folder / f"{split}.csv", workspace / "input" / f"{split}.csv")
        source = workspace / "solution.py"
        shutil.copyfile(destination / "selected_solution.py", source)
        proc = subprocess.run([sys.executable, str(FROZEN_EVALUATOR), "--worker", str(source), str(workspace),
                               str(destination), str(feature_file), target],
                              check=False, env=clean_env(), capture_output=True, text=True, timeout=300)
        (destination / "process_stderr.txt").write_text(proc.stderr)
        execution = read_json(destination / "execution.json")
        require(proc.returncode == 0 and execution["status"] == "completed", f"Worker failed: {execution}")
        require(not execution["blocked_accesses"], "Prohibited access attempted")
        require(execution["source_sha256"] == source_sha, "Executed source differs")
    metrics = {}
    for split, frame in (("validation", validation), ("test", test)):
        pred = np.load(destination / f"{split}_predictions.npy", allow_pickle=False)
        metrics[split] = score_predictions(task, frame[target], pred)
    return {"source_sha256": source_sha, "selected_node_id": selected.get("id"), "metrics": metrics}


# ---------------------------------------------------------------- B7 (SELA)

def admit_sela(task, run_dir):
    from sela_baseline.evaluate import digest as sela_digest

    saved = read_json(run_dir / "result.json")
    events = ledger(run_dir / "tokens.jsonl")
    data_dir, prepared = run_dir / "datasets" / task, ROOT / "prepared_data" / task
    checks = {
        "sela_task_seed": saved["baseline"] == "sela" and saved["task"] == task and saved["seed"] == 42,
        "role_evaluation": saved["role"] == "evaluation",
        "total_within_100k": saved["tokens_used"] <= saved["total_tokens"] == BUDGET,
        "usage_exact": saved["usage_exact"] is True,
        "ledger_reconciles": sum(e["charged_tokens"] for e in events) == saved["tokens_used"],
        "train_split_frozen": sela_digest(data_dir / "split_train.csv") == digest(prepared / "train.csv"),
        "dev_split_frozen": sela_digest(data_dir / "split_dev.csv") == digest(prepared / "validation.csv"),
        "test_never_given": sela_digest(data_dir / "split_test.csv") == sela_digest(data_dir / "split_dev.csv"),
    }
    row = {"status": saved["status"], "error": saved["error"], "finished_simulations": saved["finished_simulations"],
           "valid_simulations": saved["valid_simulations"], "selected_node": saved["selected_node"],
           "agent_tokens": saved["tokens_used"], "total_tokens_charged": saved["tokens_used"],
           "api_calls": saved["api_calls"], "saved_validation_metric": saved["best_validation_metric"]}
    return saved, checks, row


def score_sela(task, run_dir, destination, sela_python):
    """Same replay as sela_baseline/evaluate.py score_task (sela_v2), with 100k admission done above."""
    from sela_baseline.evaluate import normalise

    best = read_json(run_dir / "best_solution.json")
    data_dir, prepared = run_dir / "datasets" / task, ROOT / "prepared_data" / task
    target = read_json(prepared / "manifest.json")["target"]
    destination.mkdir(parents=True)
    out = {"metrics": {}}
    with tempfile.TemporaryDirectory(prefix="sela-budget100k-replay-") as tmp:
        replay = Path(tmp) / "replay"
        rdata, rout = replay / "datasets" / task, replay / "workspace" / task
        rdata.mkdir(parents=True)
        rout.mkdir(parents=True)
        for name in ("split_train.csv", "split_dev.csv", "split_dev_wo_target.csv", "dataset_info.json"):
            shutil.copyfile(data_dir / name, rdata / name)
        test = pd.read_csv(prepared / "test.csv")
        test.drop(columns=[target]).to_csv(rdata / "split_test_wo_target.csv", index=False)  # labels stay here
        src_data, src_out = str((run_dir / "datasets" / task).resolve()), str((run_dir / "workspace" / task).resolve())
        codes = [c.replace(src_data, str(rdata)).replace(src_out, str(rout)) if c else c for c in best["codes"]]
        (destination / "replayed_codes.json").write_text(json.dumps(codes, indent=2))
        (replay / "codes.json").write_text(json.dumps(codes))
        proc = subprocess.run([str(sela_python), "-m", "sela_baseline.evaluate", "--worker",
                               str(replay / "codes.json"), str(replay)], env=clean_env(), capture_output=True,
                              text=True, timeout=900, check=False)
        (destination / "replay_stdout.txt").write_text(proc.stdout[-20000:] + "\n" + proc.stderr[-20000:])
        execution = read_json(replay / "replay_execution.json")
        write_json(destination / "replay_execution.json", execution)
        out["replay_errors"] = execution["errors"]
        require(not execution["blocked"], f"prohibited access attempted: {execution['blocked']}")
        for split, frame in (("dev", pd.read_csv(prepared / "validation.csv")), ("test", test)):
            preds = pd.read_csv(rout / f"{split}_predictions.csv")
            column = preds["target"] if "target" in preds.columns else preds[preds.columns[-1]]
            values = np.asarray(normalise(task, column.tolist()), dtype=object if task != "california_housing" else float)
            if task == "kc1":
                values = values.astype(bool)
            out["metrics"]["validation" if split == "dev" else "test"] = score_predictions(task, frame[target], values)
            shutil.copyfile(rout / f"{split}_predictions.csv", destination / f"{split}_predictions.csv")
    node_dev = list((run_dir / "workspace" / "storage" / "SELA").rglob(f"Node-{best['node']}-dev_predictions.csv"))
    if node_dev:
        original = pd.read_csv(node_dev[0])["target"].tolist()
        replayed = pd.read_csv(destination / "dev_predictions.csv")
        replayed = (replayed["target"] if "target" in replayed.columns else replayed[replayed.columns[-1]]).tolist()
        out["dev_replay_matches_search"] = [str(v) for v in original] == [str(v) for v in replayed]
    return out


# ---------------------------------------------------------------- driver and report

def score_cell(method, task, runs, output, sela_python):
    run_dir = cell_dir(runs, method, task)
    row = {"method": method, "task": task, "run": str(run_dir), "metrics": {}}
    if not (run_dir / "result.json").exists():
        row.update(admission={"run_present": False}, scoring="not scored: run missing or did not finish")
        return row
    try:
        admit = admit_sela if method == "sela" else (lambda t, d: admit_aide(method, t, d))
        saved, checks, info = admit(task, run_dir)
    except Exception as exc:  # noqa: BLE001 -- unreadable run artifacts fail admission
        row.update(admission={"artifacts_readable": False}, scoring=f"not scored: {type(exc).__name__}: {exc}"[:500])
        return row
    row.update(info, admission=checks)
    if not all(checks.values()):
        row["scoring"] = "not scored: admission failed"
        return row
    has_solution = saved["best_validation_metric"] is not None and (
        run_dir / ("best_solution.json" if method == "sela" else "best_solution.py")).exists()
    if not has_solution:
        row["scoring"] = "not scored: no valid solution"
        return row
    try:
        destination = output / task / method
        row.update(score_sela(task, run_dir, destination, sela_python) if method == "sela"
                   else score_aide(task, run_dir, destination, row))
        row["scoring"] = "completed"
    except Exception as exc:  # noqa: BLE001 -- report failures; never retry or substitute
        row.update(scoring=f"error: {type(exc).__name__}: {exc}"[:500], metrics={})
    write_json(output / task / method / "result.json", row) if (output / task / method).exists() else None
    return row


def fmt(task, value):
    return f"{value:.4f}" if task == "california_housing" else f"{value:.2%}"


def test_value(row, task):
    ok = row and (row.get("scoring") == "completed" or row.get("status") == "completed") and row.get("metrics")
    return fmt(task, row["metrics"]["test"][KEY[task]]) if ok else "N/A"


def write_report(report, results):
    mine = {(r["method"], r["task"]): r for r in results}
    lines = ["# B5, B6 and B7 at 100,000 tokens: original-split test evaluation", "",
             "Amendment `protocols/amendment_budget100k_v1`: the only change from midterm_v1 is total_tokens = 100,000. "
             "Scored with the unchanged midterm_v1 scoring function (and, for SELA, the unchanged sela_v2 replay). "
             "No LLM calls. Seed 42, n = 1 per cell: descriptive only, no ranking or significance claims.", "",
             "## Test results: same method at 50,000 and 100,000 tokens", "",
             "| Method | Budget | California Housing RMSE ↓ | Credit G accuracy ↑ | KC1 accuracy ↑ |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for method in METHODS:
        path = EARLIER_50K[method]
        earlier = {r["task"]: r for r in read_json(path)["results"]} if path.exists() else {}
        lines.append(f"| {LABEL[method]} | 50,000 | " + " | ".join(test_value(earlier.get(t), t) for t in TASKS) + " |")
        lines.append(f"| {LABEL[method]} | **100,000** | " + " | ".join(test_value(mine[(method, t)], t) for t in TASKS) + " |")
    lines += ["", "## Runs at 100,000 tokens", "",
              "| Method | Dataset | Status | Tokens charged | Attempts completed/attempted | Drafts (B6) | SELA simulations | Admission | Scoring |",
              "| --- | --- | --- | ---: | --- | :---: | :---: | --- | --- |"]
    for method in METHODS:
        for t in TASKS:
            r = mine[(method, t)]
            failed = [k for k, ok in r["admission"].items() if not ok]
            attempts = (f"{r.get('completed_iterations')}/{r.get('attempted_iterations')}"
                        if method != "sela" and "attempted_iterations" in r else "—")
            charged = r.get("total_tokens_charged")
            lines.append(f"| {LABEL[method]} | {t} | {r.get('status', '—')} | "
                         f"{f'{charged:,}' if isinstance(charged, int) else '—'} | {attempts} | "
                         f"{r.get('num_drafts', '—') if method == 'zebra' else '—'} | "
                         f"{r.get('finished_simulations', '—') if method == 'sela' else '—'} | "
                         f"{'all passed' if not failed else 'FAILED: ' + ', '.join(failed)} | {r['scoring']} |")
    lines += ["", "## Classification diagnostics (test, 100,000 tokens)", "",
              "| Method | Dataset | Accuracy | Balanced accuracy | Positive precision | Positive recall | Positive F1 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for method in METHODS:
        for t in ("credit_g", "kc1"):
            m = mine[(method, t)]["metrics"].get("test")
            if m:
                lines.append(f"| {LABEL[method]} | {t} | {m['accuracy']:.2%} | {m['balanced_accuracy']:.2%} | "
                             f"{m['positive_precision']:.2%} | {m['positive_recall']:.2%} | {m['positive_f1']:.4f} |")
    lines += ["", "Limitations: n = 1 per cell; KC1 has train/test pattern overlap (majority reference 84.60%); "
              "B5 and B6 were designed after pilot results and this experiment after the 50,000-token results; "
              "B6 sets AIDE's number of drafts; SELA settings differ from its paper (see amendment_sela_v2). "
              "B1 at 100,000 tokens (Ghazal) is the reference point and is reported separately.", ""]
    (report / "report.md").write_text("\n".join(lines) + "\n")


def main(runs, output, report, sela_python):
    for key in SECRET_KEYS:
        os.environ.pop(key, None)
    require(not output.exists() and not report.exists(), "Use fresh output folders; no automatic re-scoring")
    require(runs.exists(), f"run folder not found: {runs}")
    output.mkdir(parents=True)
    report.mkdir(parents=True)
    plan = {"scope": "Independent original-split test scoring under amendment_budget100k_v1",
            "runs": str(runs), "evaluator_sha256": digest(FROZEN_EVALUATOR),
            "sela_evaluator_sha256": digest(SELA_EVALUATOR), "wrapper_sha256": digest(Path(__file__)),
            "amendment_checksums_sha256": digest(AMENDMENT / "checksums.json"), "llm_calls": 0}
    write_json(report / "evaluation_plan.json", plan)
    results = [score_cell(m, t, runs, output, sela_python) for m in METHODS for t in TASKS]
    write_json(report / "results.json", {"llm_calls": 0, "budget": BUDGET, "results": results,
                                          "evaluation_plan_sha256": digest(report / "evaluation_plan.json")})
    write_report(report, results)
    print(f"REPORT {report / 'report.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/budget100k_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/budget100k_test_v1")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/budget100k_test_v1")
    parser.add_argument("--sela-python", type=Path, default=Path.home() / "sela/venv/bin/python")
    args = parser.parse_args()
    main(args.runs.resolve(), args.output.resolve(), args.report.resolve(), args.sela_python)
