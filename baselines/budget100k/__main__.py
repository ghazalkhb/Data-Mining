"""Run B5 (feedback heuristic) and B6 (ZEBRA) with a 100,000-token budget.

Amendment: protocols/amendment_budget100k_v1. The only change from midterm_v1 is
total_tokens = 100,000. The policies' own code (amendments feedback_heuristic_v1
and zebra_v1) is reused unchanged; only the config passed to it differs.

    uv run python -m baselines.budget100k check
    uv run python -m baselines.budget100k run-all --run-root runs/budget100k_v1          # paid
    uv run python -m baselines.budget100k run --method zebra --task kc1 --run-root ...   # paid

``check`` makes no model call. Seed 42 only. A cell folder that already exists is
never reused, and a failed cell is reported, never restarted.
"""

import argparse
import copy
import json
import os
from pathlib import Path

from .conformance import TASKS, check, load_config

METHODS = ("feedback_heuristic", "zebra")


def cell_dir(run_root, method, task):
    return Path(run_root) / "evaluation" / task / method / "seed42"


def occupied(run_root, method, task):
    out = cell_dir(run_root, method, task)
    return out.exists() or out.with_name("seed42_zebra").exists()


def run_cell(method, task, data_root, run_root, client=None, config=None):
    """Run one cell. ``client`` is only for offline tests; None means the live API."""
    if method not in METHODS or task not in TASKS:
        raise ValueError(f"unknown cell {method}/{task}")
    if occupied(run_root, method, task):
        raise SystemExit(f"{cell_dir(run_root, method, task)} already exists; never rerun a cell into the same folder")
    config = copy.deepcopy(config or load_config())
    task_dir, out = Path(data_root) / task, cell_dir(run_root, method, task)
    if method == "feedback_heuristic":
        from baselines.feedback_heuristic.__main__ import run_one

        record = run_one(task_dir, out, client=client, config=config)
        return {"method": method, "task": task, "path": str(out), "status": record["status"],
                "best_validation_metric": record["best_validation_metric"],
                "total_tokens_charged": record["tokens_used"], "usage_exact": record["usage_exact"],
                "within_run_budget": record["tokens_used"] <= config["total_tokens"]}
    from baselines.zebra.__main__ import run_one

    summary = run_one(task_dir, out, client=client, config=config)
    return {"method": method, "task": task, "path": str(out), "status": summary.get("status"),
            "num_drafts": summary.get("num_drafts"),
            "best_validation_metric": summary.get("best_validation_metric"),
            "total_tokens_charged": summary.get("total_tokens_charged"),
            "usage_exact": summary.get("usage_exact"), "within_run_budget": summary.get("within_run_budget")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check_cmd = commands.add_parser("check", help="Verify hashes, config and splits; no model calls")
    check_cmd.add_argument("--data-root", type=Path, default=Path("prepared_data"))
    one = commands.add_parser("run", help="Run one cell (paid)")
    one.add_argument("--method", choices=METHODS, required=True)
    one.add_argument("--task", choices=TASKS, required=True)
    every = commands.add_parser("run-all", help="Run B5 and B6 on all three datasets (paid)")
    for sub in (one, every):
        sub.add_argument("--data-root", type=Path, default=Path("prepared_data"))
        sub.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()

    status = check(args.data_root)
    if args.command == "check":
        print(json.dumps(status, indent=2))
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is missing; export it in this shell (never in a file)")
    cells = ([(m, t) for m in METHODS for t in TASKS] if args.command == "run-all" else [(args.method, args.task)])
    taken = [str(cell_dir(args.run_root, m, t)) for m, t in cells if occupied(args.run_root, m, t)]
    if taken:
        raise SystemExit("Refusing to start; these cell folders already exist:\n" + "\n".join(taken))
    rows = []
    for method, task in cells:
        row = run_cell(method, task, args.data_root, args.run_root)
        rows.append(row)
        print(json.dumps(row), flush=True)
        # A failed cell is reported, not restarted with a fresh budget.
    name = "budget100k_status.json" if args.command == "run-all" else f"budget100k_status_{args.method}_{args.task}.json"
    status_path = args.run_root / name
    if status_path.exists():
        raise SystemExit(f"{status_path} exists; rows printed above were not saved again")
    status_path.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Status: {status_path}")


if __name__ == "__main__":
    main()
