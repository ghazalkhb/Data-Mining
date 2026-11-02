"""Run ZEBRA (adapted to AIDE) under the midterm_v1 controls plus amendment_zebra_v1.

    uv run python -m baselines.zebra check
    uv run python -m baselines.zebra run-all --run-root runs/zebra_v1     # paid

``check`` makes no model call. ``run-all`` runs seed 42 once per dataset.
"""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "protocols/midterm_v1/agent_config.json"
AMENDMENT = ROOT / "protocols/amendment_zebra_v1"
TASKS = ("california_housing", "credit_g", "kc1")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(data_root):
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
            if not path.exists() or sha256(path) != expected:
                errors.append(f"split missing or differs from midterm_v1: {path}")
    if errors:
        raise SystemExit("Conformance check failed:\n" + "\n".join(errors))
    return {"status": "ok", "amendment": "zebra_v1", "tasks": list(TASKS)}


def run_one(task_dir, output, seed=42, client=None, config=None):
    from baselines.common.runner import run

    from .controller import elicit, plan
    from .policy import ZebraAllocation

    task_dir, output = Path(task_dir), Path(output)
    frozen = config or json.loads(CONFIG.read_text())
    manifest = json.loads((task_dir / "manifest.json").read_text())
    side = output.parent / f"{output.name}_zebra"
    side.mkdir(parents=True, exist_ok=False)
    if client is None:
        from anthropic import Anthropic

        client = Anthropic(max_retries=0, timeout=120.0)
    summary = {"task": manifest["name"], "seed": seed, "run_budget": frozen["total_tokens"]}
    try:
        curves, record = elicit(client, frozen["model"], manifest, seed, frozen["total_tokens"],
                                side / "controller_tokens.jsonl")
    except Exception as exc:  # noqa: BLE001 -- a failed controller is a failed cell, never retried
        summary.update(status="controller_error", error=f"{type(exc).__name__}: {exc}")
        (side / "zebra_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
    agent_budget = frozen["total_tokens"] - record["controller_tokens"]
    decided = plan(curves, agent_budget, frozen["iterations"])
    config = copy.deepcopy(frozen)
    config["search"]["num_drafts"] = decided["num_drafts"]
    summary.update(curves=curves, controller=record, agent_budget=agent_budget, **decided)
    (side / "zebra_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    result = run(config, task_dir, ZebraAllocation(agent_budget), output, seed, client=client, role="evaluation")
    summary.update(status=result["status"], error=result["error"],
                   best_validation_metric=result["best_validation_metric"],
                   agent_tokens=result["tokens_used"],
                   total_tokens_charged=result["tokens_used"] + record["controller_tokens"],
                   usage_exact=result["usage_exact"])
    summary["within_run_budget"] = summary["total_tokens_charged"] <= frozen["total_tokens"]
    (side / "zebra_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "run-all"):
        sub = commands.add_parser(name)
        sub.add_argument("--data-root", type=Path, default=Path("prepared_data"))
        if name == "run-all":
            sub.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    status = check(args.data_root)
    if args.command == "check":
        print(json.dumps(status, indent=2))
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is missing; export it in this shell (never in a file)")
    rows = []
    for task in TASKS:
        output = args.run_root / "evaluation" / task / "zebra" / "seed42"
        if output.exists() or output.with_name("seed42_zebra").exists():
            raise SystemExit(f"{output} already exists; never rerun a cell into the same folder")
        summary = run_one(args.data_root / task, output)
        row = {k: summary.get(k) for k in ("task", "status", "num_drafts", "best_validation_metric",
                                           "total_tokens_charged", "usage_exact")}
        rows.append(row)
        print(json.dumps(row))
    (args.run_root / "zebra_status.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
