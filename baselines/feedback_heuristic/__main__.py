"""Run the feedback-heuristic policy under the frozen midterm_v1 controls.

Usage (paid live calls; ANTHROPIC_API_KEY must be exported in the shell):

    uv run python -m baselines.feedback_heuristic check
    uv run python -m baselines.feedback_heuristic run-all --run-root runs/feedback_heuristic_v1

``check`` makes no model call. ``run-all`` runs the three evaluation cells
(seed 42 only, one run per dataset) with the exact frozen agent configuration.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "protocols/midterm_v1/agent_config.json"
AMENDMENT = ROOT / "protocols/amendment_feedback_heuristic_v1"
TASKS = ("california_housing", "credit_g", "kc1")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
            key = f"prepared_data/{task}/{split}"
            path = Path(data_root) / task / split
            expected = v1[key] if isinstance(v1[key], str) else v1[key]["sha256"]
            if not path.exists():
                errors.append(f"missing split: {path}")
            elif sha256(path) != expected:
                errors.append(f"split differs from midterm_v1: {path}")
    if errors:
        raise SystemExit("Conformance check failed:\n" + "\n".join(errors))
    return {"status": "ok", "config": str(CONFIG.relative_to(ROOT)), "tasks": list(TASKS)}


def run_one(task_dir, output, seed=42, client=None, config=None):
    from baselines.common.runner import run

    from .policy import FeedbackHeuristic

    config = config or json.loads(CONFIG.read_text())
    manifest = json.loads((Path(task_dir) / "manifest.json").read_text())
    policy = FeedbackHeuristic(output, manifest["maximize"])
    return run(config, task_dir, policy, output, seed, client=client, role="evaluation")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check_cmd = commands.add_parser("check", help="Verify amendment hashes and splits; no model calls")
    check_cmd.add_argument("--data-root", type=Path, default=Path("prepared_data"))
    one = commands.add_parser("run", help="Run one dataset (paid)")
    one.add_argument("--task", choices=TASKS, required=True)
    one.add_argument("--data-root", type=Path, default=Path("prepared_data"))
    one.add_argument("--run-root", type=Path, required=True)
    every = commands.add_parser("run-all", help="Run all three datasets (paid)")
    every.add_argument("--data-root", type=Path, default=Path("prepared_data"))
    every.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()

    status = check(args.data_root)
    if args.command == "check":
        print(json.dumps(status, indent=2))
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is missing; export it in this shell (never in a file)")
    tasks = TASKS if args.command == "run-all" else (args.task,)
    summary = []
    for task in tasks:
        output = args.run_root / "evaluation" / task / "feedback_heuristic" / "seed42"
        if output.exists():
            raise SystemExit(f"{output} already exists; never rerun a cell into the same folder")
        record = run_one(args.data_root / task, output)
        summary.append({"task": task, "path": str(output), "status": record["status"],
                        "best_validation_metric": record["best_validation_metric"],
                        "tokens_used": record["tokens_used"], "usage_exact": record["usage_exact"]})
        print(json.dumps(summary[-1]))
        # A failed cell is reported, not restarted with a fresh budget.
    status_path = args.run_root / "feedback_heuristic_status.json"
    status_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Status: {status_path}")


if __name__ == "__main__":
    main()
