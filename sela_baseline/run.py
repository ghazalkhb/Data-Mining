"""Run SELA (official MetaGPT code) under the midterm_v1 token budget. Paid when run-all is used.

    ~/sela/venv/bin/python -m sela_baseline.run check
    ~/sela/venv/bin/python -m sela_baseline.run run-all --run-root runs/sela_v2

Each dataset runs in its own process (SELA keeps search state in class-level
attributes). Inside the worker: seed 42, SELA's MCTS with its defaults (10
rollouts, max depth 4, reflection on, insights generated from scratch), the
strict 50,000-token cap from capped_llm, and selection of the finished node with
the best externally computed dev (validation) score when the search stops.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("california_housing", "credit_g", "kc1")
FROZEN_CONFIG = ROOT / "protocols/midterm_v1/agent_config.json"
AMENDMENT = ROOT / "protocols/amendment_sela_v2"
ROLLOUTS = 10
PLACEHOLDER_CONFIG = """llm:
  api_type: "anthropic"
  model: "{model}"
  api_key: "set-from-ANTHROPIC_API_KEY-environment-variable"
  max_token: {output_limit}
  stream: false
  timeout: 120
"""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(data_root):
    errors = []
    checksums = AMENDMENT / "checksums.json"
    if checksums.exists():
        for name, digest in json.loads(checksums.read_text())["files"].items():
            if not (ROOT / name).exists() or sha256(ROOT / name) != digest:
                errors.append(f"missing or changed: {name}")
    else:
        errors.append("amendment checksums missing")
    v1 = json.loads((ROOT / "protocols/midterm_v1/checksums.json").read_text())["external_files"]
    for task in TASKS:
        for split in ("manifest.json", "train.csv", "validation.csv", "test.csv"):
            expected = v1[f"prepared_data/{task}/{split}"]
            expected = expected if isinstance(expected, str) else expected["sha256"]
            path = Path(data_root) / task / split
            if not path.exists() or sha256(path) != expected:
                errors.append(f"split missing or differs from midterm_v1: {path}")
    home_config = Path.home() / ".metagpt" / "config2.yaml"
    if home_config.exists():
        errors.append(f"{home_config} exists and would override the run config; move it away first")
    try:
        import metagpt  # noqa: F401
    except ImportError:
        errors.append("MetaGPT is not installed in this Python; use the .sela-venv interpreter")
    if errors:
        raise SystemExit("Conformance check failed:\n" + "\n".join(errors))
    return {"status": "ok", "amendment": "sela_v2", "tasks": list(TASKS), "rollouts": ROLLOUTS}


def worker(task, run_dir, client_factory=None, rollouts=ROLLOUTS, *, config=None, seed=42):
    """Runs inside the per-task process, cwd = run_dir, METAGPT_PROJECT_ROOT = run_dir."""
    import asyncio
    import random

    import numpy as np

    from baselines.common.budget import BudgetStop, TokenBudget
    from sela_baseline.capped_llm import RunAbort, install

    run_dir = Path(run_dir)
    config = config or json.loads(FROZEN_CONFIG.read_text())
    budget = TokenBudget(config["total_tokens"])
    install(budget, run_dir / "tokens.jsonl", config["output_limit"], client_factory)
    random.seed(seed)
    np.random.seed(seed)

    from metagpt.ext.sela.run_experiment import get_args
    from metagpt.ext.sela.runner.mcts import MCTSRunner
    from metagpt.ext.sela.search.tree_search import Node

    finished = []
    original_run_node = Node.run_node

    async def recording_run_node(self, role=None):
        out = await original_run_node(self, role)
        if isinstance(self.raw_reward, dict) and "train_score" in self.raw_reward:
            solution = out[1] if isinstance(out, tuple) else None
            record = {"node": self.id, "depth": self.depth, "dev_score": self.raw_reward.get("dev_score"),
                      "codes": solution["codes"] if solution else None,
                      "tokens_after": budget.used}
            finished.append(record)
            (run_dir / "finished_nodes.json").write_text(json.dumps(finished, indent=2))
        return out

    Node.run_node = recording_run_node
    args = get_args(cmd=False)
    args.task, args.rollouts, args.from_scratch = task, rollouts, True
    status, error = "rollouts_completed", None
    try:
        asyncio.run(MCTSRunner(args).run_experiment())
    except BudgetStop as exc:
        status, error = "budget_exhausted", str(exc)
    except RunAbort as exc:
        status, error = "error", f"RunAbort: {exc}"
    except Exception as exc:  # noqa: BLE001 -- persist failed runs for auditing; never retried
        status, error = "error", f"{type(exc).__name__}: {exc}"

    from sela_baseline.prepare import METRIC

    maximize = METRIC[task] != "rmse"
    valid = [r for r in finished if isinstance(r["dev_score"], (int, float)) and np.isfinite(r["dev_score"])
             and r["codes"] and r["dev_score"] != -1]
    best = None
    for r in valid:  # first finished node wins ties
        if best is None or (r["dev_score"] > best["dev_score"] if maximize else r["dev_score"] < best["dev_score"]):
            best = r
    if best:
        (run_dir / "best_solution.json").write_text(json.dumps(best, indent=2))
        (run_dir / "best_solution.py").write_text("\n\n# ---- next task ----\n\n".join(c for c in best["codes"] if c))
    summary = {"baseline": "sela", "task": task, "role": "evaluation", "seed": seed, "status": status, "error": error,
               "metric": METRIC[task], "maximize": maximize, "rollouts_requested": rollouts,
               "finished_simulations": len(finished), "valid_simulations": len(valid),
               "selected_node": best["node"] if best else None,
               "best_validation_metric": best["dev_score"] if best else None,
               "tokens_used": budget.used, "total_tokens": budget.total,
               "usage_exact": all(e["usage_known"] for e in budget.events),
               "within_budget": budget.used <= budget.total, "api_calls": len(budget.events)}
    (run_dir / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def launch(task, data_root, run_dir, extra_env=None):
    from sela_baseline.prepare import build

    config = json.loads(FROZEN_CONFIG.read_text())
    run_dir = Path(run_dir).resolve()
    build(data_root, run_dir, task)
    (run_dir / "config").mkdir()
    (run_dir / "config" / "config2.yaml").write_text(
        PLACEHOLDER_CONFIG.format(model=config["model"], output_limit=config["output_limit"]))
    env = {**os.environ, "METAGPT_PROJECT_ROOT": str(run_dir), "PYTHONPATH": str(ROOT), **(extra_env or {})}
    with open(run_dir / "worker_log.txt", "w") as log:
        proc = subprocess.run([sys.executable, "-m", "sela_baseline.run", "worker", "--task", task,
                               "--run-dir", str(run_dir)], cwd=run_dir, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    result_path = run_dir / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    return {"task": task, "status": "error", "error": f"worker exited {proc.returncode}; see worker_log.txt"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "run-all"):
        sub = commands.add_parser(name)
        sub.add_argument("--data-root", type=Path, default=ROOT / "prepared_data")
        if name == "run-all":
            sub.add_argument("--run-root", type=Path, required=True)
    work = commands.add_parser("worker")
    work.add_argument("--task", choices=TASKS, required=True)
    work.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "worker":
        worker(args.task, args.run_dir)
        return
    status = check(args.data_root)
    if args.command == "check":
        print(json.dumps(status, indent=2))
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is missing; export it in this shell (never in a file)")
    rows = []
    for task in TASKS:
        run_dir = args.run_root / "evaluation" / task / "sela" / "seed42"
        if run_dir.exists():
            raise SystemExit(f"{run_dir} already exists; never rerun a cell into the same folder")
        result = launch(task, args.data_root, run_dir)
        row = {k: result.get(k) for k in ("task", "status", "finished_simulations", "best_validation_metric",
                                           "tokens_used", "usage_exact")}
        rows.append(row)
        print(json.dumps(row), flush=True)
    args.run_root.mkdir(parents=True, exist_ok=True)
    (args.run_root / "sela_status.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
