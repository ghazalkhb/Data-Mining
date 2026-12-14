"""Independent test scoring of the SELA runs (amendment_sela_v2). Local only; no LLM calls.

    ~/sela/venv/bin/python -m sela_baseline.evaluate

SELA's agent never saw the test split (its "test" files were dev placeholders).
For each dataset, the selected node's final per-task code is replayed once, in
order, in a fresh process whose data folder holds train, dev and the real test
features (no labels). Paths in the code are rewritten from the run folder to the
replay folder; nothing else is changed. The replay may read only CSVs in that
folder and has no network. Its test predictions are scored with the unchanged
midterm_v1 scoring function; its dev predictions are compared with the dev
predictions SELA scored during the search (reported, not used to select).
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TASKS = ("california_housing", "credit_g", "kc1")
KEY = {"california_housing": "rmse", "credit_g": "accuracy", "kc1": "accuracy"}
PILOT_RESULTS = ROOT / "reports/original_test_evaluation_v1/results.json"
EXTRA_RESULTS = {"feedback_heuristic": ROOT / "reports/feedback_heuristic_test_v1/results.json",
                 "zebra": ROOT / "reports/zebra_test_v1/results.json"}
SECRET_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalise(task, values):
    """Predeclared label normalisation: KC1 predictions as booleans; others unchanged."""
    if task != "kc1":
        return values
    mapping = {"True": True, "False": False, "true": True, "false": False, "1": True, "0": False, 1: True, 0: False}
    return [v if isinstance(v, bool) else mapping.get(v, v) for v in values]


def replay_worker(code_file, replay_dir, seed=42):
    """Runs in a separate process: execute each task's code in one namespace, like the notebook."""
    import runpy  # noqa: F401  (keeps stdlib importable before the audit hook)

    replay_dir = Path(replay_dir).resolve()
    allowed = str(replay_dir)
    blocked = []

    def audit(event, args):
        if event == "socket.connect":
            blocked.append("network")
            raise PermissionError("No network in replay")
        if (event == "open" and isinstance(args[0], (str, os.PathLike)) and str(args[0]).endswith(".csv")
                and not str(Path(args[0]).resolve()).startswith(allowed)):
            blocked.append(str(args[0]))
            raise PermissionError("CSV access outside the replay folder")

    codes = json.loads(Path(code_file).read_text())
    sys.addaudithook(audit)
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    os.chdir(replay_dir)
    namespace, errors = {"__name__": "__sela_replay__"}, []
    for index, code in enumerate(codes):
        if not code:
            continue
        try:
            exec(compile(code, f"<task {index + 1}>", "exec"), namespace)  # noqa: S102 -- replaying the agent's own code is the point
        except Exception as exc:  # noqa: BLE001 -- notebook semantics: a failing cell does not stop later cells
            errors.append({"task": index + 1, "error": f"{type(exc).__name__}: {exc}"[:500]})
    (replay_dir / "replay_execution.json").write_text(json.dumps({"errors": errors, "blocked": blocked}, indent=2))


def score_task(task, run_dir, output_root, *, seed=42, budget=50000, scorer=None, replay_python=None):
    import numpy as np
    import pandas as pd

    from scripts.evaluate_original_test_splits import score_predictions

    scorer = scorer or score_predictions
    result = json.loads((run_dir / "result.json").read_text())
    events = [json.loads(line) for line in (run_dir / "tokens.jsonl").read_text().splitlines() if line.strip()]
    data_dir = run_dir / "datasets" / task
    prepared = ROOT / "prepared_data" / task
    manifest = json.loads((prepared / "manifest.json").read_text())
    target = manifest["target"]
    checks = {
        "sela_task_seed": result["baseline"] == "sela" and result["task"] == task and result["seed"] == seed,
        "within_50k": result["tokens_used"] <= result["total_tokens"] == budget,
        "usage_exact": result["usage_exact"] is True,
        "ledger_reconciles": sum(e["charged_tokens"] for e in events) == result["tokens_used"],
        "train_split_frozen": digest(data_dir / "split_train.csv") == digest(prepared / "train.csv"),
        "dev_split_frozen": digest(data_dir / "split_dev.csv") == digest(prepared / "validation.csv"),
        "test_never_given": digest(data_dir / "split_test.csv") == digest(data_dir / "split_dev.csv"),
    }
    row = {"task": task, "status": result["status"], "error": result["error"], "admission": checks,
           "finished_simulations": result["finished_simulations"], "selected_node": result["selected_node"],
           "agent_tokens": result["tokens_used"], "api_calls": result["api_calls"],
           "saved_validation_metric": result["best_validation_metric"], "metrics": {}}
    if not all(checks.values()) or not (run_dir / "best_solution.json").exists():
        row["scoring"] = "not scored: " + ("admission failed" if not all(checks.values()) else "no valid solution")
        return row
    best = json.loads((run_dir / "best_solution.json").read_text())
    out = output_root / task
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="sela-replay-") as tmp:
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
        (out / "replayed_codes.json").write_text(json.dumps(codes, indent=2))
        (replay / "codes.json").write_text(json.dumps(codes))
        env = {k: v for k, v in os.environ.items() if k not in SECRET_KEYS}
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(ROOT))
        try:
            proc = subprocess.run([str(replay_python or sys.executable), "-m", "sela_baseline.evaluate", "--worker",
                                   str(replay / "codes.json"), str(replay), "--seed", str(seed)], env=env, capture_output=True,
                                  text=True, timeout=900, check=False)
            (out / "replay_stdout.txt").write_text(proc.stdout[-20000:] + "\n" + proc.stderr[-20000:])
            execution = json.loads((replay / "replay_execution.json").read_text())
            (out / "replay_execution.json").write_text(json.dumps(execution, indent=2))
            row["replay_errors"] = execution["errors"]
            if execution["blocked"]:
                raise PermissionError(f"prohibited access attempted: {execution['blocked']}")
            for split, frame in (("dev", pd.read_csv(prepared / "validation.csv")), ("test", test)):
                preds = pd.read_csv(rout / f"{split}_predictions.csv")
                column = preds["target"] if "target" in preds.columns else preds[preds.columns[-1]]
                values = np.asarray(normalise(task, column.tolist()), dtype=object if task != "california_housing" else float)
                if task == "kc1":
                    values = values.astype(bool)
                row["metrics"]["validation" if split == "dev" else "test"] = scorer(task, frame[target], values)
                shutil.copyfile(rout / f"{split}_predictions.csv", out / f"{split}_predictions.csv")
            node_dev = list((run_dir / "workspace" / "storage" / "SELA").rglob(f"Node-{best['node']}-dev_predictions.csv"))
            if node_dev:
                original = pd.read_csv(node_dev[0])["target"].tolist()
                replayed = pd.read_csv(out / "dev_predictions.csv")
                replayed = (replayed["target"] if "target" in replayed.columns else replayed[replayed.columns[-1]]).tolist()
                row["dev_replay_matches_search"] = [str(v) for v in original] == [str(v) for v in replayed]
            row["scoring"] = "completed"
        except Exception as exc:  # noqa: BLE001 -- report failures; never retry or substitute
            row.update(scoring=f"error: {type(exc).__name__}: {exc}"[:500], metrics={})
    (out / "result.json").write_text(json.dumps(row, indent=2, default=str))
    return row


def fmt(task, value):
    return f"{value:.4f}" if task == "california_housing" else f"{value:.2%}"


def write_report(report, results):
    earlier = [(r["baseline"], r) for r in json.loads(PILOT_RESULTS.read_text())["results"]]
    for name, path in EXTRA_RESULTS.items():
        if path.exists():
            earlier += [(name, r) for r in json.loads(path.read_text())["results"]]
    table = {(r["task"], name): r for name, r in earlier}
    intro = ("SELA (official MetaGPT implementation, pinned) under the same 50,000-token cap, model, splits and seed. "
             "Its selected code is replayed once on the hidden test features and scored with the unchanged midterm_v1 "
             "function. No LLM calls in scoring. n = 1 per cell: descriptive only.")
    lines = ["# SELA under the shared token budget: original-split test evaluation", "", intro, "",
             "## Test results next to earlier policies", "",
             "| Policy | California Housing RMSE ↓ | Credit G accuracy ↑ | KC1 accuracy ↑ |", "| --- | ---: | ---: | ---: |"]
    for name in ("aide_capped", "equal_allocation", "fixed_schedule", "budget_aware", "feedback_heuristic", "zebra"):
        cells = []
        for t in TASKS:
            r = table.get((t, name))
            ok = r and (r.get("status") == "completed" or r.get("scoring") == "completed") and r.get("metrics")
            cells.append(fmt(t, r["metrics"]["test"][KEY[t]]) if ok else "N/A")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    mine = {r["task"]: r for r in results}
    lines.append("| **sela** (amendment) | " + " | ".join(
        fmt(t, mine[t]["metrics"]["test"][KEY[t]]) if mine[t].get("scoring") == "completed" else "N/A" for t in TASKS) + " |")
    lines += ["", "## SELA runs", "",
              "| Dataset | Status | Finished simulations | Selected node | API calls | Tokens / 50,000 | Validation (search) | Validation (replay) | Dev replay matches | Replay errors | Admission | Scoring |",
              "| --- | --- | :---: | --- | ---: | ---: | ---: | ---: | :---: | :---: | --- | --- |"]
    for t in TASKS:
        r = mine[t]
        saved = r.get("saved_validation_metric")
        val = r["metrics"].get("validation", {}).get(KEY[t])
        failed = [k for k, ok in r["admission"].items() if not ok]
        lines.append(f"| {t} | {r['status']} | {r['finished_simulations']} | {r['selected_node']} | {r['api_calls']} | "
                     f"{r['agent_tokens']:,} | {fmt(t, saved) if isinstance(saved, (int, float)) else 'N/A'} | "
                     f"{fmt(t, val) if val is not None else 'N/A'} | {r.get('dev_replay_matches_search', '—')} | "
                     f"{len(r.get('replay_errors', []))} | {'all passed' if not failed else 'FAILED: ' + ', '.join(failed)} | {r['scoring']} |")
    note = ("Deviations from the SELA paper, all predeclared in protocols/amendment_sela_v2: Claude Sonnet 5.5 instead of "
            "DeepSeek-V2.5; a 50,000-token cap; the test split hidden from the agent; numpy, pandas, scipy and scikit-learn "
            "only; accuracy/RMSE as the selection metric. KC1 caveats from midterm_v1 apply (majority reference 84.60%).")
    lines += ["", note, ""]
    (report / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", nargs=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/sela_v2")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/sela_test_v2")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/sela_test_v2")
    args = parser.parse_args()
    if args.worker:
        replay_worker(*args.worker, seed=args.seed)
        return
    if args.output.exists() or args.report.exists():
        raise SystemExit("Use fresh output folders; no automatic re-scoring")
    args.report.mkdir(parents=True)
    results = [score_task(t, (args.runs / "evaluation" / t / "sela" / "seed42").resolve(), args.output.resolve())
               for t in TASKS]
    (args.report / "results.json").write_text(json.dumps({"llm_calls": 0, "results": results}, indent=2, default=str))
    write_report(args.report, results)
    print(f"REPORT {args.report / 'report.md'}")


if __name__ == "__main__":
    main()
