"""Compare validation-based candidate selection on the three original tasks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_bank_candidates import ENV, ROOT, pilot, replay
from scripts.evaluate_original_test_splits import score_predictions, select_by_validation

PROJECT = ROOT if (ROOT / "runs" / "all_baselines_anthropic_50k_v2").is_dir() else ROOT.parents[2]
OUT = ROOT / "reports" / "original_datasets_candidate_audit_v1"
DATA = ROOT / "prepared_data"
HOUSING = "california_housing"
TASKS = (HOUSING, "credit_g", "kc1")
TARGETS = {t: json.loads((DATA / t / "manifest.json").read_text())["target"] for t in TASKS}
BANDS = np.quantile(pd.read_csv(DATA / HOUSING / "train.csv")[TARGETS[HOUSING]], [.25, .5, .75])


def config():
    return {
        "criteria": {HOUSING: "minimize mean of four target-band RMSEs",
                     "credit_g": "maximize balanced accuracy", "kc1": "maximize balanced accuracy"},
        "housing_training_quartiles": BANDS.tolist(),
        "tie_rule": "keep original selection if tied, otherwise first candidate in journal",
        "agent_seed": 42,
        "dataset_files_sha256": {
            task: {path.name: pilot.digest(path) for path in sorted((DATA / task).glob("*"))}
            for task in TASKS
        },
    }


def metrics(task, truth, pred):
    if task == "kc1" and pred.dtype.kind in "US":
        values = np.char.lower(pred.astype(str))
        if not set(values).issubset({"true", "false"}):
            raise ValueError("Unexpected KC1 prediction labels")
        pred = values == "true"
    out = score_predictions(task, truth, pred)
    if task == HOUSING:
        bands = np.searchsorted(BANDS, truth, side="right")
        errors = (truth - pred) ** 2
        band_scores = [float(np.sqrt(np.mean(errors[bands == i]))) for i in range(4)]
        if not np.isfinite(band_scores).all():
            raise ValueError("All four target bands must have finite RMSE")
        out.update(band_rmse=band_scores, mean_band_rmse=float(np.mean(band_scores)))
    return out


def runs():
    groups = [
        (50000, PROJECT / "runs" / "all_baselines_anthropic_50k_v2"),
        (100000, PROJECT / "runs" / "b1_b4_anthropic_100k_v1"),
        (50000, ROOT / "runs" / "three_state_feedback_50k_v1"),
    ]
    for budget, group in groups:
        for p in sorted((group / "evaluation").glob("*/*/seed42/journal.json")):
            task, policy = p.parts[-4:-2]
            if task not in TASKS:
                continue
            record = json.loads((p.parent / "result.json").read_text())
            pilot.require(record["split_manifest_sha256"] == pilot.digest(DATA / task / "manifest.json"),
                          f"Split mismatch {p}")
            nodes = json.loads(p.read_text())
            maximize = task != HOUSING
            selected = select_by_validation(nodes, maximize)
            pilot.require(selected["code"] == (p.parent / "best_solution.py").read_text(), f"Selection mismatch {p}")
            yield (task, budget, policy), nodes, selected["id"]


def measure(task, node, split):
    source_hash = hashlib.sha256(node["code"].encode()).hexdigest()
    truth = pd.read_csv(DATA / task / f"{split}.csv")[TARGETS[task]].to_numpy()
    destination = OUT / "predictions" / task / source_hash
    try:
        pred = replay(node["code"], split, destination, data_dir=DATA / task, target=TARGETS[task])
    except ValueError as error:
        if "BrokenProcessPool" not in str(error):
            raise
        pred = replay(node["code"], split, destination, data_dir=DATA / task, target=TARGETS[task],
                      replay_env={**ENV, "LOKY_MAX_CPU_COUNT": "1"})
    return metrics(task, truth, pred)


def audit(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    pilot.write_json(OUT / "audit_protocol.json", config())
    groups = list(runs())
    jobs = []
    for key, nodes, selected in groups:
        jobs.extend((key, n, selected) for n in nodes)

    def evaluate(item):
        key, node, selected = item
        task, budget, policy = key
        row = {"dataset": task, "budget": budget, "policy": policy, "seed": 42,
               "node": node["id"], "original_selection": node["id"] == selected,
               "logged_score": node.get("metric")}
        if node["is_buggy"] or not isinstance(node.get("metric"), (float, int)):
            return {**row, "status": "no valid journal score"}
        try:
            return {**row, **measure(task, node, "validation"), "status": "scored"}
        except (ValueError, OSError, RuntimeError, pilot.subprocess.SubprocessError) as exc:
            return {**row, "status": str(exc)[:350]}

    print(f"Auditing {len(jobs)} completed journal entries across {len(groups)} runs.", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(evaluate, jobs))
    pd.DataFrame(rows).to_csv(OUT / "validation_candidates.csv", index=False)
    choices = []
    for key, _, _ in groups:
        task, budget, policy = key
        group = [r for r in rows if (r["dataset"], r["budget"], r["policy"]) == key]
        old = next(r for r in group if r["original_selection"])
        valid = [r for r in group if r["status"] == "scored"]
        if old["status"] != "scored":
            continue
        if task == HOUSING:
            new = min(valid, key=lambda r: (r["mean_band_rmse"], not r["original_selection"]))
        else:
            new = max(valid, key=lambda r: (r["balanced_accuracy"], r["original_selection"]))
        choices.append({"original": old, "new": new})
    pilot.write_json(OUT / "frozen_validation_choices.json", choices)
    print(f"Validation selections frozen for {len(choices)} runs.", flush=True)


def holdout(workers):
    pilot.require(json.loads((OUT / "audit_protocol.json").read_text()) == config(), "Audit protocol mismatch")
    choices = json.loads((OUT / "frozen_validation_choices.json").read_text())
    programs = {key: {n["id"]: n for n in nodes} for key, nodes, _ in runs()}

    def compare(choice):
        old, new = choice["original"], choice["new"]
        task, budget, policy = old["dataset"], old["budget"], old["policy"]
        key = (task, budget, policy)
        row = {"dataset": task, "budget": budget, "policy": policy, "seed": 42,
               "original_node": old["node"], "new_node": new["node"]}
        for label, item in (("original", old), ("new", new)):
            try:
                scores = measure(task, programs[key][item["node"]], "test")
                row.update({f"{label}_{metric}": val for metric, val in scores.items()})
            except (ValueError, OSError, RuntimeError, pilot.subprocess.SubprocessError) as exc:
                row[f"{label}_error"] = str(exc)[:350]
        return row

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(compare, choices))
    pd.DataFrame(rows).to_csv(OUT / "holdout_comparison.csv", index=False)
    print(f"Completed {len(rows)} held-out comparisons.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("audit", "holdout"))
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    (audit if args.stage == "audit" else holdout)(args.workers)
