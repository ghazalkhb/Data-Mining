import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Shared-budget AIDE baselines")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Create shared 60/20/20 data splits")
    prepare.add_argument("--data-dir", type=Path, default=Path("Data"))
    prepare.add_argument("--output", type=Path, default=Path("prepared_data"))
    prepare.add_argument("--seed", type=int, default=42)
    run = commands.add_parser("run", help="Run a baseline using the real AIDE agent")
    run.add_argument(
        "--baseline",
        required=True,
        choices=["aide_capped", "equal_allocation", "fixed_schedule", "budget_aware"],
    )
    run.add_argument(
        "--config", type=Path, default=Path("baselines/configs/default.json")
    )
    run.add_argument("--task", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--frozen-schedule", type=Path)
    tune = commands.add_parser(
        "tune", help="Run fixed schedules on development datasets"
    )
    tune.add_argument(
        "--config", type=Path, default=Path("baselines/configs/default.json")
    )
    tune.add_argument(
        "--candidates",
        type=Path,
        default=Path("baselines/configs/schedule_candidates.json"),
    )
    tune.add_argument("--tasks", type=Path, nargs="+", required=True)
    tune.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    tune.add_argument("--output", type=Path, required=True)
    select = commands.add_parser(
        "freeze", help="Freeze the best schedule from development results"
    )
    select.add_argument("--results", type=Path, nargs="+", required=True)
    select.add_argument("--output", type=Path, required=True)
    all_runs = commands.add_parser("run-all", help="Run every baseline on every task, tune fixed schedules, and report")
    all_runs.add_argument("--data-root", type=Path, default=Path("prepared_data"))
    all_runs.add_argument("--run-root", type=Path, default=Path("runs/all_baselines"))
    all_runs.add_argument("--config", type=Path, default=Path("baselines/configs/default.json"))
    all_runs.add_argument("--candidates", type=Path, default=Path("baselines/configs/schedule_candidates.json"))
    all_runs.add_argument("--seed", type=int, default=42)
    all_runs.add_argument("--development-seeds", type=int, nargs="+", default=[42, 43, 44])
    all_runs.add_argument("--provider", choices=("openai", "anthropic"))
    all_runs.add_argument("--model")
    all_runs.add_argument("--total-tokens", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        from .common.data import prepare

        result = prepare(args.data_dir, args.output, args.seed)
    elif args.command == "freeze":
        from .fixed_schedule.select import freeze

        result = freeze(args.results, args.output)
    elif args.command == "run-all":
        from .run_all import run_all
        report, structured, status = run_all(args.data_root, args.run_root, args.config,
                                             args.seed, args.candidates, args.development_seeds,
                                             provider=args.provider, model=args.model,
                                             total_tokens=args.total_tokens)
        result = {"report": str(report), "structured_report": str(structured), "status": str(status)}
    else:
        from .common.runner import run

        config = json.loads(args.config.read_text())
        if args.command == "tune":
            from .fixed_schedule import FixedSchedule
            from .fixed_schedule.select import freeze

            candidates = json.loads(args.candidates.read_text())
            # Validate all candidates before any model call.
            for weights in candidates.values():
                FixedSchedule(weights).ceiling(
                    0, config["total_tokens"], config["iterations"]
                )
            args.output.mkdir(parents=True, exist_ok=False)
            paths = []
            for name, weights in candidates.items():
                if Path(name).name != name:
                    raise ValueError("candidate names must be plain directory names")
                for task_index, task in enumerate(args.tasks):
                    for seed in args.seeds:
                        output = args.output / name / f"task-{task_index}-seed-{seed}"
                        record = run(
                            config,
                            task,
                            FixedSchedule(weights),
                            output,
                            seed,
                            role="development",
                        )
                        if record["status"] == "error":
                            raise RuntimeError(
                                f"development run failed: {output / 'result.json'}"
                            )
                        paths.append(output / "result.json")
            result = freeze(paths, args.output / "frozen_schedule.json")
        else:
            from .aide_capped import AIDECapped
            from .budget_aware import BudgetAware
            from .equal_allocation import EqualAllocation

            if args.baseline == "fixed_schedule":
                if not args.frozen_schedule:
                    parser.error(
                        "fixed_schedule requires --frozen-schedule from development tuning"
                    )
                from .fixed_schedule.select import load_frozen

                policy = load_frozen(args.frozen_schedule, config, args.task)
            else:
                policy = {
                    "aide_capped": AIDECapped,
                    "equal_allocation": EqualAllocation,
                    "budget_aware": BudgetAware,
                }[args.baseline]()
            result = run(config, args.task, policy, args.output, args.seed)
            if args.frozen_schedule:
                import shutil

                shutil.copyfile(
                    args.frozen_schedule, args.output / "frozen_schedule.json"
                )
        print(json.dumps(result, indent=2))
        if args.command == "run" and result["status"] == "error":
            raise SystemExit(1)
        return
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
