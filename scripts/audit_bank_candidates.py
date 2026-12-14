"""Replay saved Bank Marketing candidates and compare validation selection rules."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_bank_marketing as pilot
from scripts import run_bank_full as full
from scripts.evaluate_original_test_splits import select_by_validation

OUT = ROOT / "reports" / "bank_marketing_candidate_audit_v1"
ENV = {key: value for key, value in os.environ.items()
       if not key.endswith(("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD"))}
ENV.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1", LOKY_MAX_CPU_COUNT="2")


def metrics(truth, pred):
    if len(pred) != len(truth) or not set(pred).issubset({"yes", "no"}):
        raise ValueError("Unexpected prediction length or labels")
    return {"accuracy": accuracy_score(truth, pred),
            "balanced_accuracy": balanced_accuracy_score(truth, pred),
            "positive_recall": recall_score(truth, pred, pos_label="yes")}


def replay(code, split, destination, *, data_dir=pilot.DATA, target="y", replay_env=None):
    destination.mkdir(parents=True, exist_ok=True)
    cache = destination / f"{split}_predictions.npy"
    if cache.exists():
        return np.load(cache, allow_pickle=False)
    with tempfile.TemporaryDirectory(prefix="p09-candidate-") as temp:
        workspace = Path(temp)
        (workspace / "input").mkdir()
        for name in ("train", "validation"):
            (workspace / "input" / f"{name}.csv").write_bytes(
                (data_dir / f"{name}.csv").read_bytes())
        source = workspace / "candidate.py"
        source.write_text(code)
        features = workspace / "features.csv"
        pd.read_csv(data_dir / f"{split}.csv").drop(columns=target).to_csv(features, index=False)
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/evaluate_original_test_splits.py"),
             "--worker", str(source), str(workspace), str(workspace), str(features), target],
            env=ENV if replay_env is None else replay_env, capture_output=True, check=True, timeout=240)
        status = json.loads((workspace / "execution.json").read_text())
        if status["status"] != "completed" or status["blocked_accesses"]:
            raise ValueError(status.get("error", str(status["blocked_accesses"])))
        path = workspace / "test_predictions.npy" if split == "test" else workspace / "validation_predictions.npy"
        pred = np.load(path, allow_pickle=False)
        with tempfile.NamedTemporaryFile(dir=destination, suffix=".npy", delete=False) as file:
            np.save(file, pred, allow_pickle=False)
        Path(file.name).replace(cache)
        return pred


def load_runs():
    for budget in full.BUDGETS:
        for policy in full.POLICIES:
            for seed in pilot.SEEDS:
                parent = pilot.RUNS if budget == 50000 and policy in pilot.POLICIES else full.RUNS / str(budget)
                path = parent / policy / f"seed{seed}"
                if policy == "sela":
                    nodes = json.loads((path / "finished_nodes.json").read_text())
                    selected = json.loads((path / "best_solution.json").read_text())["node"]
                else:
                    nodes = json.loads((path / "journal.json").read_text())
                    selected = select_by_validation(nodes, True)["id"]
                yield (budget, policy, seed), path, nodes, selected


def audit(workers):
    pilot.verify()
    truth = pd.read_csv(pilot.DATA / "validation.csv").y.to_numpy()
    jobs, groups = {}, []
    OUT.mkdir(parents=True, exist_ok=True)
    for key, path, nodes, selected in load_runs():
        entries = []
        for node in nodes:
            is_sela = key[1] == "sela"
            node_id = str(node["node"] if is_sela else node["id"])
            metric = node.get("dev_score" if is_sela else "metric")
            row = {"budget": key[0], "policy": key[1], "seed": key[2], "node": node_id,
                   "stage": "simulation" if is_sela else node.get("stage"),
                   "logged_accuracy": metric, "original_selection": node_id == str(selected)}
            if is_sela:
                prediction_path = next(path.glob(f"workspace/**/Node-{node_id}-dev_predictions.csv"), None)
                if prediction_path:
                    job_id = str(prediction_path)
                    jobs[job_id] = lambda p=prediction_path: pd.read_csv(p)["target"].to_numpy()
                else:
                    job_id = None
                    row["status"] = "archived SELA validation predictions unavailable"
            elif node["is_buggy"] or not isinstance(metric, (float, int)):
                job_id = None
                row["status"] = "completed without a valid validation score"
            else:
                job_id = hashlib.sha256(node["code"].encode()).hexdigest()
                row["source_sha256"] = job_id
                jobs[job_id] = lambda c=node["code"], k=job_id: replay(c, "validation", OUT / "predictions" / k)
            entries.append((row, job_id))
        groups.append(entries)

    def evaluate(item):
        try:
            pred = item[1]()
            return item[0], (metrics(truth, pred), pred)
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            return item[0], ({"status": str(error)[:400]}, None)

    print(f"Checking {len(jobs)} distinct programs or archived prediction files.", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outputs = dict(pool.map(evaluate, jobs.items()))
    rows, choices = [], []
    for entries in groups:
        selected_row, selected_id = next((row, key) for row, key in entries if row["original_selection"])
        selected_pred = outputs.get(selected_id, ({}, None))[1]
        for row, key in entries:
            if key is not None:
                result, pred = outputs[key]
                row.update(result)
                if pred is not None:
                    row["status"] = "scored"
                    if selected_pred is not None:
                        row["disagreement_with_selected"] = float(np.mean(pred != selected_pred))
            rows.append(row)
        scored = [row for row, _ in entries if row["status"] == "scored"]
        if selected_row["status"] != "scored":
            continue
        # Keep the original selection on a balanced-accuracy tie.
        winner = max(scored, key=lambda row: (row["balanced_accuracy"], row["original_selection"]))
        choices.append({"original": selected_row, "balanced_accuracy_choice": winner,
                        "gain_validation_balanced_accuracy": winner["balanced_accuracy"] - selected_row["balanced_accuracy"]})
    pd.DataFrame(rows).to_csv(OUT / "validation_candidates.csv", index=False)
    pilot.write_json(OUT / "validation_choices.json", choices)
    print(f"Validation audit complete: {len(rows)} nodes, {len(choices)} comparable runs.", flush=True)


def holdout(workers):
    truth = pd.read_csv(pilot.DATA / "test.csv").y.to_numpy()
    choices = json.loads((OUT / "validation_choices.json").read_text())
    # Freeze selections before running any of the held-out comparisons.
    primary = [r for r in choices if r["original"]["policy"] == "gated_feedback"]
    pilot.write_json(OUT / "holdout_selection_plan.json", {
        "primary_policy": "gated_feedback", "primary_metric": "balanced_accuracy",
        "secondary_metrics": ["accuracy", "positive_recall"],
        "selection_inputs": "validation only", "gated_run_choices": primary,
        "other_aide_run_choices": [r for r in choices if r["original"]["policy"] not in ("gated_feedback", "sela")],
    })
    by_key = {
        key: {str(node["id"]): node["code"] for node in nodes}
        for key, _, nodes, _ in load_runs() if key[1] != "sela"
    }
    saved = pd.read_csv(full.REPORT / "results.csv").set_index(["budget", "policy", "seed"])

    def score_choice(item):
        old, new = item["original"], item["balanced_accuracy_choice"]
        key = old["budget"], old["policy"], old["seed"]
        out = {**dict(zip(("budget", "policy", "seed"), key)), "original_node": old["node"],
               "new_node": new["node"], "validation_gain_balanced_accuracy": item["gain_validation_balanced_accuracy"]}
        prior = saved.loc[key]
        out.update(previous_accuracy=prior.accuracy, previous_balanced_accuracy=prior.balanced_accuracy)
        for role, row in (("original_replay", old), ("new_selection", new)):
            try:
                pred = replay(by_key[key][row["node"]], "test", OUT / "predictions" / row["source_sha256"])
                out.update({f"{role}_{metric}": value for metric, value in metrics(truth, pred).items()})
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                out[f"{role}_error"] = str(exc)[:400]
        return out

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(score_choice, [r for r in choices if r["original"]["policy"] != "sela"]))
    pd.DataFrame(results).to_csv(OUT / "holdout_comparison.csv", index=False)
    print(f"Holdout comparison complete: {len(results)} runs.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("audit", "holdout"))
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    (audit if args.stage == "audit" else holdout)(args.workers)
