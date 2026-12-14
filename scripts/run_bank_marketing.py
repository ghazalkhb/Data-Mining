"""Prepare and evaluate the Bank Marketing extension of the main 50k comparison."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.aide_capped.policy import AIDECapped
from baselines.common.runner import run
from baselines.feedback_heuristic.__main__ import run_one as run_feedback
from baselines.gated_feedback.__main__ import run_one as run_gated
from baselines.three_state_feedback.__main__ import run_one as run_three_state
from scripts.evaluate_original_test_splits import digest, require, select_by_validation, write_json

TASK = "bank_marketing"
POLICIES = ("aide_capped", "feedback_heuristic", "three_state_feedback", "gated_feedback")
SEEDS = (101, 102)
DATA = ROOT / "prepared_data" / TASK
REPORT = ROOT / "reports" / "bank_marketing_50k_v1"
RUNS = ROOT / "runs" / "bank_marketing_50k_v1"
CONFIG = ROOT / "protocols" / "midterm_v1" / "agent_config.json"
SOURCE = ROOT / "Data" / "bank-additional-full.csv"
SPLITS = ("train", "validation", "test")


def prepare():
    frame = pd.read_csv(SOURCE, sep=";").drop(columns="duration")
    require(len(frame) == 41188 and set(frame.y) == {"yes", "no"}, "Unexpected UCI data")
    development, test = train_test_split(range(len(frame)), test_size=.2,
                                         random_state=42, stratify=frame.y)
    train, validation = train_test_split(development, test_size=.25, random_state=42,
                                         stratify=frame.iloc[development].y)
    DATA.mkdir()
    artifact_hashes = {}
    for name, rows in zip(SPLITS, (train, validation, test)):
        path = DATA / f"{name}.csv"
        frame.iloc[rows].to_csv(path, index=False)
        artifact_hashes[name] = digest(path)
    write_json(DATA / "manifest.json", {
        "name": TASK, "target": "y", "metric": "accuracy", "kind": "classification",
        "maximize": True, "split_seed": 42, "source_sha256": digest(SOURCE),
        "source": "https://archive.ics.uci.edu/dataset/222/bank+marketing",
        "excluded_features": ["duration"],
        "rows": dict(zip(SPLITS, (train, validation, test))),
        "split_sha256": artifact_hashes,
    })
    REPORT.mkdir()
    write_json(REPORT / "evaluation_plan.json", {
        "policies": POLICIES, "agent_seeds": SEEDS, "budget_per_run": 50000,
        "manifest_sha256": digest(DATA / "manifest.json"), "config_sha256": digest(CONFIG),
        "metrics": ["accuracy", "balanced_accuracy"], "selection": "best completed validation accuracy",
        "plan_code_sha256": digest(__file__),
    })


def verify():
    plan = json.loads((REPORT / "evaluation_plan.json").read_text())
    require(plan["manifest_sha256"] == digest(DATA / "manifest.json") and
            plan["config_sha256"] == digest(CONFIG) and
            plan["plan_code_sha256"] == digest(__file__), "Frozen plan mismatch")
    manifest = json.loads((DATA / "manifest.json").read_text())
    for split in SPLITS:
        require(manifest["split_sha256"][split] == digest(DATA / f"{split}.csv"), f"Split changed: {split}")
    return json.loads(CONFIG.read_text())


def score(source, destination):
    destination.mkdir(parents=True)
    truth = pd.read_csv(DATA / "test.csv")
    features = destination / "test_features.csv"
    truth.drop(columns="y").to_csv(features, index=False)
    with tempfile.TemporaryDirectory(prefix="bank-marketing-test-") as temp:
        workspace = Path(temp)
        (workspace / "input").mkdir()
        for split in ("train", "validation"):
            shutil.copyfile(DATA / f"{split}.csv", workspace / "input" / f"{split}.csv")
        env = {key: value for key, value in os.environ.items() if not key.endswith("_API_KEY")}
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "evaluate_original_test_splits.py"),
             "--worker", str(source), str(workspace), str(destination), str(features), "y"],
            check=True, env=env, timeout=300,
        )
    evidence = json.loads((destination / "execution.json").read_text())
    require(evidence["status"] == "completed" and not evidence["blocked_accesses"] and
            evidence["source_sha256"] == digest(source), f"Test worker failed: {evidence}")
    pred = np.load(destination / "test_predictions.npy", allow_pickle=False)
    require(set(pred).issubset({"yes", "no"}), "Invalid Bank Marketing labels")
    return {"accuracy": accuracy_score(truth.y, pred),
            "balanced_accuracy": balanced_accuracy_score(truth.y, pred)}


def evaluate(policy, seed):
    config = verify()
    folder = RUNS / policy / f"seed{seed}"
    if policy == "aide_capped":
        record = run(config, DATA, AIDECapped(), folder, seed, role="evaluation")
    else:
        execute = {"feedback_heuristic": run_feedback, "three_state_feedback": run_three_state,
                   "gated_feedback": run_gated}[policy]
        record = execute(DATA, folder, seed=seed, config=config)
    require(record["usage_exact"] and record["within_budget"], "Run usage failed admission")
    spent = sum(json.loads(line)["charged_tokens"] for line in (folder / "tokens.jsonl").read_text().splitlines())
    require(spent == record["tokens_used"] <= config["total_tokens"], "Ledger does not reconcile")
    result = {key: record[key] for key in ("status", "tokens_used", "completed_iterations",
                                          "attempted_iterations", "best_validation_metric")}
    result.update(policy=policy, seed=seed)
    if record["best_validation_metric"] is not None:
        source = folder / "best_solution.py"
        node = select_by_validation(json.loads((folder / "journal.json").read_text()), True)
        require(node["code"] == source.read_text() and node["metric"] == record["best_validation_metric"],
                "Selected program mismatch")
        try:
            result.update(score(source, REPORT / policy / f"seed{seed}"), scoring="completed")
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            result["scoring"] = f"error: {error}"
    else:
        result["scoring"] = "no valid solution"
    write_json(folder / "evaluation.json", result)
    print(json.dumps(result), flush=True)


def summarize():
    columns = ("policy", "seed", "status", "tokens_used", "completed_iterations",
               "attempted_iterations", "best_validation_metric", "accuracy", "balanced_accuracy", "scoring")
    with (REPORT / "results.csv").open("w", newline="") as output:
        table = csv.DictWriter(output, fieldnames=columns)
        table.writeheader()
        for policy in POLICIES:
            for seed in SEEDS:
                path = RUNS / policy / f"seed{seed}" / "evaluation.json"
                if path.exists():
                    table.writerow(json.loads(path.read_text()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    commands.add_parser("check")
    commands.add_parser("summarize")
    cell = commands.add_parser("run")
    cell.add_argument("policy", choices=POLICIES)
    cell.add_argument("seed", type=int, choices=SEEDS)
    args = cli.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "check":
        assert verify()["total_tokens"] == 50000
        print("Frozen configuration and splits verified.")
    elif args.command == "run":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            cli.error("Anthropic API credential required")
        evaluate(args.policy, args.seed)
    else:
        summarize()
