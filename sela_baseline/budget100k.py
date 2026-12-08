"""Run B7 (SELA, amendment sela_v2 code) with a 100,000-token budget.

Amendment: protocols/amendment_budget100k_v1. sela_baseline/run.py is reused
unchanged; this module only points its config path at the amendment config
(total_tokens = 100,000, everything else as midterm_v1) inside each worker.

    ~/sela/venv/bin/python -m sela_baseline.budget100k check
    ~/sela/venv/bin/python -m sela_baseline.budget100k selftest --task credit_g    # offline, fake Claude
    ~/sela/venv/bin/python -m sela_baseline.budget100k run-all --run-root runs/budget100k_v1   # paid

``check`` and ``selftest`` make no model call.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from baselines.budget100k.conformance import CONFIG, ROOT, TASKS, check as amendment_check, load_config
from sela_baseline import run as sela_run


def check(data_root):
    status = sela_run.check(data_root)  # sela_v2 hashes, splits, ~/.metagpt/config2.yaml, MetaGPT import
    status.update(amendment_check(data_root))
    return status


def worker(task, run_dir, fake=False):
    load_config()
    sela_run.FROZEN_CONFIG = CONFIG
    factory = None
    if fake:
        from sela_baseline.selftest import FakeAsyncAnthropic

        factory = FakeAsyncAnthropic
    return sela_run.worker(task, run_dir, client_factory=factory)


def launch(task, data_root, run_dir, fake=False):
    """As sela_run.launch, but the worker runs this module so it uses the 100k config."""
    from sela_baseline.prepare import build

    config = load_config()
    run_dir = Path(run_dir).resolve()
    build(data_root, run_dir, task)
    (run_dir / "config").mkdir()
    (run_dir / "config" / "config2.yaml").write_text(
        sela_run.PLACEHOLDER_CONFIG.format(model=config["model"], output_limit=config["output_limit"]))
    env = {**os.environ, "METAGPT_PROJECT_ROOT": str(run_dir), "PYTHONPATH": str(ROOT)}
    command = [sys.executable, "-m", "sela_baseline.budget100k", "worker", "--task", task, "--run-dir", str(run_dir)]
    if fake:
        env.pop("ANTHROPIC_API_KEY", None)
        command.append("--fake")
    with open(run_dir / "worker_log.txt", "w") as log:
        proc = subprocess.run(command, cwd=run_dir, env=env, stdout=log, stderr=subprocess.STDOUT,
                              timeout=3000 if fake else None, check=False)
    result_path = run_dir / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    return {"task": task, "status": "error", "error": f"worker exited {proc.returncode}; see worker_log.txt"}


def selftest(task, data_root):
    """Offline: real SELA code and data, fake Claude (thinking block before text), 100k config."""
    run_dir = Path(tempfile.mkdtemp(prefix="sela-budget100k-selftest-")) / "seed42"
    result = launch(task, data_root, run_dir, fake=True)
    ledger = run_dir / "tokens.jsonl"
    events = [json.loads(line) for line in ledger.read_text().splitlines() if line] if ledger.exists() else []
    test_rows = (Path(data_root) / task / "test.csv").read_bytes()
    leaked = [str(p) for p in run_dir.rglob("*.csv") if p.read_bytes() == test_rows]
    checks = {
        "budget_is_100k": result.get("total_tokens") == 100_000,
        "within_budget": result.get("within_budget") is True,
        "ledger_reconciles": bool(events) and sum(e["charged_tokens"] for e in events) == result.get("tokens_used"),
        "solution_selected": result.get("selected_node") is not None,
        "test_split_absent": not leaked,
    }
    print(json.dumps({"run_dir": str(run_dir), "result": result, "checks": checks}, indent=2))
    if not all(checks.values()):
        raise SystemExit("selftest FAILED; see " + str(run_dir / "worker_log.txt"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "selftest", "run-all"):
        sub = commands.add_parser(name)
        sub.add_argument("--data-root", type=Path, default=ROOT / "prepared_data")
        if name == "run-all":
            sub.add_argument("--run-root", type=Path, required=True)
        if name == "selftest":
            sub.add_argument("--task", choices=TASKS, default="credit_g")
    work = commands.add_parser("worker")
    work.add_argument("--task", choices=TASKS, required=True)
    work.add_argument("--run-dir", type=Path, required=True)
    work.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.command == "worker":
        worker(args.task, args.run_dir, fake=args.fake)
        return
    status = check(args.data_root)
    if args.command == "check":
        print(json.dumps(status, indent=2))
        return
    if args.command == "selftest":
        selftest(args.task, args.data_root)
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is missing; export it in this shell (never in a file)")
    cells = [args.run_root / "evaluation" / task / "sela" / "seed42" for task in TASKS]
    taken = [str(c) for c in cells if c.exists()]
    if taken:
        raise SystemExit("Refusing to start; these cell folders already exist:\n" + "\n".join(taken))
    rows = []
    for task, run_dir in zip(TASKS, cells):
        result = launch(task, args.data_root, run_dir)
        row = {k: result.get(k) for k in ("task", "status", "finished_simulations", "best_validation_metric",
                                           "tokens_used", "total_tokens", "usage_exact", "within_budget")}
        rows.append(row)
        print(json.dumps(row), flush=True)
    args.run_root.mkdir(parents=True, exist_ok=True)
    status_path = args.run_root / "sela_budget100k_status.json"
    if status_path.exists():
        raise SystemExit(f"{status_path} exists; rows printed above were not saved again")
    status_path.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
