"""Run the three-state feedback heuristic under midterm_v1 plus amendment_three_state_feedback_v1.

Usage (paid live calls; ANTHROPIC_API_KEY must be exported in the shell):

    uv run python -m baselines.three_state_feedback check
    uv run python -m baselines.three_state_feedback run-all --budget 50000 --run-root runs/three_state_feedback_50k_v1
    uv run python -m baselines.three_state_feedback run-all --budget 100000 --run-root runs/three_state_feedback_100k_v1

``check`` makes no model call. ``run-all`` runs the three evaluation cells (seed
42, one run per dataset). The agent configuration is the frozen midterm_v1
config; with ``--budget 100000`` only ``total_tokens`` changes (see the amendment).
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "protocols/midterm_v1/agent_config.json"
AMENDMENT = ROOT / "protocols/amendment_three_state_feedback_v1"
TASKS = ("california_housing", "credit_g", "kc1")
BUDGETS = (50_000, 100_000)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_for(budget):
    if budget not in BUDGETS:
        raise ValueError(f"budget must be one of {BUDGETS}")
    config = json.loads(CONFIG.read_text())
    config["total_tokens"] = budget
    return config


def check(data_root):
    """Fail closed if the amendment, frozen config or splits have drifted."""
    checksums = json.loads((AMENDMENT / "checksums.json").read_text())
    errors = []
    for name, digest in checksums["files"].items():
        path = ROOT / name
        if not path.exists():
            errors.append(f"missing: {name}")
        elif sha256(path) != digest:
            errors.append(f"changed: {name}")
    v1 = json.loads((ROOT / "protocols/midterm_v1/checksums.json").read_text())["external_files"]
    for task in TASKS:
        for split in ("manifest.json", "train.csv", "validation.csv", "test.csv"):
            expected = v1[f"prepared_data/{task}/{split}"]
            expected = expected if isinstance(expected, str) else expected["sha256"]
            path = Path(data_root) / task / split
            if not path.exists():
                errors.append(f"missing split: {path}")
            elif sha256(path) != expected:
                errors.append(f"split differs from midterm_v1: {path}")
    if errors:
        raise SystemExit("Conformance check failed:\n" + "\n".join(errors))
    return {"status": "ok", "amendment": "three_state_feedback_v1", "budgets": list(BUDGETS), "tasks": list(TASKS)}


def run_one(task_dir, output, budget=50_000, seed=42, client=None, config=None):
    from baselines.common.runner import run

    from .policy import ThreeStateFeedback

    config = config or config_for(budget)
    manifest = json.loads((Path(task_dir) / "manifest.json").read_text())
    policy = ThreeStateFeedback(output, manifest["maximize"], manifest["metric"])
    return run(config, task_dir, policy, output, seed, client=client, role="evaluation")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check_cmd = commands.add_parser("check", help="Verify amendment hashes and splits; no model calls")
    check_cmd.add_argument("--data-root", type=Path, default=Path("prepared_data"))
    for name, text in (("run", "Run one dataset (paid)"), ("run-all", "Run all three datasets (paid)")):
        cmd = commands.add_parser(name, help=text)
        if name == "run":
            cmd.add_argument("--task", choices=TASKS, required=True)
        cmd.add_argument("--budget", type=int, choices=BUDGETS, required=True)
        cmd.add_argument("--data-root", type=Path, default=Path("prepared_data"))
        cmd.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()

    status = check(args.data_root)
    if args.command == "check":
        print(json.dumps(status, indent=2))
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is missing; export it in this shell (never in a file)")
    tasks = TASKS if args.command == "run-all" else (args.task,)
    for task in tasks:
        output = args.run_root / "evaluation" / task / "three_state_feedback" / "seed42"
        if output.exists():
            raise SystemExit(f"{output} already exists; never rerun a cell into the same folder")
    summary = []
    for task in tasks:
        output = args.run_root / "evaluation" / task / "three_state_feedback" / "seed42"
        record = run_one(args.data_root / task, output, budget=args.budget)
        summary.append({"task": task, "budget": args.budget, "path": str(output), "status": record["status"],
                        "best_validation_metric": record["best_validation_metric"],
                        "completed_iterations": record["completed_iterations"],
                        "tokens_used": record["tokens_used"], "usage_exact": record["usage_exact"]})
        print(json.dumps(summary[-1]))
        # A failed cell is reported, not restarted with a fresh budget.
    status_path = args.run_root / f"three_state_feedback_status_{args.command}.json"
    if status_path.exists():
        status_path = args.run_root / f"three_state_feedback_status_{args.command}_{len(list(args.run_root.glob('three_state_feedback_status_*')))}.json"
    status_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Status: {status_path}")


if __name__ == "__main__":
    main()
