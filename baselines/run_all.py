"""Run the 12 evaluation cells and leave-one-task-out schedule tuning."""

import argparse
import json
import os
from pathlib import Path

from .common.report import build_report


def run_all(data_root, run_root, config_path, seed, candidate_path, dev_seeds,
            provider=None, model=None, total_tokens=None):
    from .aide_capped import AIDECapped
    from .budget_aware import BudgetAware
    from .common.data import TASKS
    from .common.runner import run
    from .equal_allocation import EqualAllocation
    from .fixed_schedule import FixedSchedule
    from .fixed_schedule.select import freeze

    data_root, run_root = Path(data_root), Path(run_root)
    config = json.loads(Path(config_path).read_text())
    if provider is not None:
        config["provider"] = provider
    if model is not None:
        config["model"] = model
    if total_tokens is not None:
        config["total_tokens"] = total_tokens
    provider = config.get("provider", "openai")
    credential = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(provider)
    if credential is None:
        raise ValueError("provider must be 'openai' or 'anthropic'")
    if not os.environ.get(credential):
        raise RuntimeError(f"{credential} is missing; export it in this shell before running live baselines")
    candidates = json.loads(Path(candidate_path).read_text())
    policies = {"aide_capped": AIDECapped, "equal_allocation": EqualAllocation,
                "budget_aware": BudgetAware}
    all_tasks = list(TASKS)
    summary = {"evaluation_runs": [], "schedule_folds": []}
    for eval_task in all_tasks:
        evaluation_path = data_root / eval_task
        dev_tasks = [data_root / name for name in all_tasks if name != eval_task]
        fold_root = run_root / "schedule_development" / f"exclude_{eval_task}"
        result_paths = []
        for candidate, weights in candidates.items():
            FixedSchedule(weights).ceiling(0, config["total_tokens"], config["iterations"])
            for dev_task in dev_tasks:
                for dev_seed in dev_seeds:
                    out = fold_root / candidate / dev_task.name / f"seed{dev_seed}"
                    record = run(config, dev_task, FixedSchedule(weights), out, dev_seed, role="development")
                    result_paths.append(out / "result.json")
                    if record["status"] == "error" or not record["usage_exact"]:
                        raise RuntimeError(f"Schedule-development run invalid; see {out / 'result.json'}")
        frozen_path = run_root / "frozen_schedules" / f"exclude_{eval_task}" / "frozen_schedule.json"
        frozen_path.parent.mkdir(parents=True, exist_ok=True)
        frozen = freeze(result_paths, frozen_path)
        summary["schedule_folds"].append({"task": eval_task, "frozen_schedule": str(frozen_path),
                                         "weights": frozen["weights"], "mean_ranks": frozen["mean_ranks"]})

        policies["fixed_schedule"] = lambda frozen=frozen: FixedSchedule(frozen["weights"])
        # Each task receives each of the four methods with the same main seed/config.
        for baseline in ("aide_capped", "equal_allocation", "fixed_schedule", "budget_aware"):
            policy = policies[baseline]() if baseline != "fixed_schedule" else policies[baseline]()
            out = run_root / "evaluation" / eval_task / baseline / f"seed{seed}"
            record = run(config, evaluation_path, policy, out, seed, role="evaluation")
            if baseline == "fixed_schedule":
                (out / "frozen_schedule.json").write_text(frozen_path.read_text())
            summary["evaluation_runs"].append({"task": eval_task, "baseline": baseline, "path": str(out),
                                               "status": record["status"], "tokens_used": record["tokens_used"]})
            if record["status"] == "error":
                print(f"Run error: {out / 'result.json'}; continuing other matrix cells.")
    report, structured = build_report(run_root, run_root / "report.md")
    summary_path = run_root / "run_all_status.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return report, structured, summary_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("prepared_data"))
    parser.add_argument("--run-root", type=Path, default=Path("runs/all_baselines"))
    parser.add_argument("--config", type=Path, default=Path("baselines/configs/default.json"))
    parser.add_argument("--candidates", type=Path, default=Path("baselines/configs/schedule_candidates.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--development-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--provider", choices=("openai", "anthropic"))
    parser.add_argument("--model", help="Provider model ID; defaults to the config's model")
    parser.add_argument("--total-tokens", type=int,
                        help="Override the per-run shared token cap from the config")
    args = parser.parse_args()
    paths = [args.data_root / task for task in ("california_housing", "credit_g", "kc1")]
    missing = [str(path) for path in paths if not (path / "manifest.json").exists()]
    if missing:
        parser.error("missing prepared task splits: " + ", ".join(missing) + "; run `uv run python -m baselines prepare`")
    report, structured, status = run_all(args.data_root, args.run_root, args.config, args.seed,
                                         args.candidates, args.development_seeds,
                                         provider=args.provider, model=args.model,
                                         total_tokens=args.total_tokens)
    print(f"Reports: {report}, {structured}; status: {status}")


if __name__ == "__main__":
    main()
