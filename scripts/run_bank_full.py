"""Run and collect the Bank Marketing benchmark at both token budgets."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_bank_marketing as pilot
from baselines.budget_aware.policy import BudgetAware
from baselines.equal_allocation.policy import EqualAllocation
from baselines.fixed_schedule.policy import FixedSchedule
from baselines.zebra.__main__ import run_one as run_zebra

POLICIES = (
    "aide_capped", "equal_allocation", "fixed_schedule", "budget_aware",
    "feedback_heuristic", "zebra", "sela", "three_state_feedback", "gated_feedback",
)
WEIGHTS = [4, 4, 3, 3, 2, 2, 1, 1, 1, 1]
BUDGETS = (50000, 100000)
RUNS = ROOT / "runs" / "bank_marketing_full_v1"
REPORT = ROOT / "reports" / "bank_marketing_full_v1"


def plan():
    config = pilot.verify()
    contract = {
        "policies": POLICIES, "seeds": pilot.SEEDS, "budgets": BUDGETS,
        "fixed_weights": WEIGHTS, "split": pilot.digest(pilot.DATA / "manifest.json"),
        "config": config, "existing_50k_cells": list(pilot.POLICIES),
        "runner_sha256": pilot.digest(__file__),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    path = REPORT / "plan.json"
    if path.exists():
        pilot.require(json.loads(path.read_text()) == json.loads(json.dumps(contract)), "Plan mismatch")
    else:
        pilot.write_json(path, contract)
    return config


def evaluate(policy, budget, seed):
    config = plan()
    config["total_tokens"] = budget
    folder = RUNS / str(budget) / policy / f"seed{seed}"
    destination = REPORT / str(budget) / policy / f"seed{seed}"
    if policy == "sela":
        from scripts.run_bank_sela import evaluate as evaluate_sela
        return evaluate_sela(config, seed, folder, destination)
    static = {
        "aide_capped": pilot.AIDECapped, "equal_allocation": EqualAllocation,
        "fixed_schedule": lambda: FixedSchedule(WEIGHTS), "budget_aware": BudgetAware,
    }
    adaptive = {"feedback_heuristic": pilot.run_feedback, "three_state_feedback": pilot.run_three_state,
                "gated_feedback": pilot.run_gated}
    if policy == "zebra":
        wrapper = run_zebra(pilot.DATA, folder, seed=seed, config=config)
        side = folder.with_name(folder.name + "_zebra")
        if not (folder / "result.json").exists():
            charges = sum(json.loads(line)["charged_tokens"] for line in
                          (side / "controller_tokens.jsonl").read_text().splitlines())
            pilot.write_json(side / "evaluation.json", {
                "policy": policy, "budget": budget, "seed": seed, "status": wrapper["status"],
                "tokens_used": charges, "scoring": wrapper["error"],
            })
            print(wrapper["status"], flush=True)
            return
        record = json.loads((folder / "result.json").read_text())
        controller = sum(json.loads(line)["charged_tokens"] for line in
                         (side / "controller_tokens.jsonl").read_text().splitlines())
        pilot.require(wrapper["total_tokens_charged"] == record["tokens_used"] + controller,
                      "ZEBRA controller charges differ from its ledger")
    elif policy in static:
        controller = 0
        record = pilot.run(config, pilot.DATA, static[policy](), folder, seed, role="evaluation")
    else:
        controller = 0
        record = adaptive[policy](pilot.DATA, folder, seed=seed, config=config)

    events = [json.loads(line) for line in (folder / "tokens.jsonl").read_text().splitlines()]
    spend = sum(e["charged_tokens"] for e in events)
    result = {key: record[key] for key in ("status", "completed_iterations", "attempted_iterations",
                                          "best_validation_metric")}
    result.update(policy=policy, seed=seed, budget=budget, tokens_used=spend + controller)
    if not record["usage_exact"] or spend != record["tokens_used"] or spend + controller > budget:
        result["scoring"] = "token ledger admission failed"
    elif record["best_validation_metric"] is None:
        result["scoring"] = "no valid solution"
    else:
        try:
            source = folder / "best_solution.py"
            node = pilot.select_by_validation(json.loads((folder / "journal.json").read_text()), True)
            pilot.require(node["code"] == source.read_text() and node["metric"] ==
                          record["best_validation_metric"], "Selected program mismatch")
            result.update(pilot.score(source, destination), scoring="completed")
        except (ValueError, OSError, pilot.subprocess.SubprocessError) as error:
            result["scoring"] = f"error: {error}"
    pilot.write_json(folder / "evaluation.json", result)
    print(json.dumps(result), flush=True)


def summarize():
    columns = ("policy", "budget", "seed", "status", "tokens_used", "completed_iterations",
               "attempted_iterations", "best_validation_metric", "accuracy", "balanced_accuracy",
               "scoring", "source")
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "results.csv").open("w", newline="") as output:
        table = csv.DictWriter(output, fieldnames=columns)
        table.writeheader()
        for budget in BUDGETS:
            for policy in POLICIES:
                for seed in pilot.SEEDS:
                    original = budget == 50000 and policy in pilot.POLICIES
                    root = pilot.RUNS if original else RUNS / str(budget)
                    folder = root / policy / f"seed{seed}"
                    path = folder / "evaluation.json"
                    if not path.exists() and policy == "zebra":
                        path = folder.with_name(folder.name + "_zebra") / "evaluation.json"
                    result = json.loads(path.read_text()) if path.exists() else {
                        "policy": policy, "seed": seed, "scoring": "pending"}
                    result.update(budget=budget, source="prior Bank Marketing run" if original else "new run")
                    table.writerow(result)
    print(REPORT / "results.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    commands.add_parser("summarize")
    cell = commands.add_parser("run")
    cell.add_argument("policy", choices=POLICIES)
    cell.add_argument("budget", type=int, choices=BUDGETS)
    cell.add_argument("seed", type=int, choices=pilot.SEEDS)
    args = cli.parse_args()
    if args.command == "plan":
        plan()
    elif args.command == "run":
        evaluate(args.policy, args.budget, args.seed)
    else:
        summarize()
