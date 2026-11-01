"""Freeze, verify, or check conformance to the post-pilot midterm protocol.

Every command is local; this module never starts an experiment or calls an API.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "protocols/midterm_v1"
TASKS = ("california_housing", "credit_g", "kc1")
BASELINES = ("aide_capped", "equal_allocation", "fixed_schedule", "budget_aware")
PILOT = ROOT / "runs/all_baselines_anthropic_50k_v2"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def file_record(path):
    return {"sha256": digest(path), "bytes": Path(path).stat().st_size}


def verify_file_map(root, records):
    errors = []
    for name, expected in records.items():
        path = root / name
        if not path.is_file():
            errors.append(f"Missing file: {name}")
        elif digest(path) != expected["sha256"]:
            errors.append(f"SHA-256 mismatch: {name}")
    return errors


def runtime_versions():
    return {
        name: importlib.metadata.version(name)
        for name in ("numpy", "pandas", "scipy", "scikit-learn", "anthropic", "openai")
    }


def freeze(output):
    require(not output.exists(), f"Refusing to overwrite frozen version: {output}")
    require(output.is_relative_to(ROOT), "Frozen output must be inside the project")
    external = set()

    def track(path):
        path = Path(path)
        external.add(path)
        return relative(path)

    config_source = ROOT / "baselines/configs/anthropic_sonnet_50k.json"
    candidates_source = ROOT / "baselines/configs/schedule_candidates.json"
    config, candidates = read_json(config_source), read_json(candidates_source)
    require(
        config["total_tokens"] == 50000 and config["iterations"] == 10,
        "Unexpected pilot config",
    )
    original = {}
    raw_names = {
        "california_housing": "california_housing.csv",
        "credit_g": "dataset_31_credit-g.arff",
        "kc1": "kc1.arff",
    }
    for task in TASKS:
        folder = ROOT / "prepared_data" / task
        manifest = read_json(folder / "manifest.json")
        raw = ROOT / "Data" / raw_names[task]
        require(digest(raw) == manifest["source_sha256"], f"Raw source drift: {task}")
        original[task] = {
            "data_root": relative(folder),
            "manifest": track(folder / "manifest.json"),
            "source": track(raw),
            "source_sha256": manifest["source_sha256"],
            "target": manifest["target"],
            "primary_metric": manifest["metric"],
            "maximize": manifest["maximize"],
            "split_seed": manifest["split_seed"],
            "split_rows": {name: len(rows) for name, rows in manifest["rows"].items()},
            "files": {
                split: track(folder / f"{split}.csv")
                for split in ("train", "validation", "test")
            },
        }
    grouped_root = ROOT / "prepared_data/kc1_grouped_sensitivity"
    grouped = read_json(ROOT / "reports/kc1_grouped_sensitivity/protocol.json")
    grouped_files = {
        split: track(grouped_root / f"{split}.csv")
        for split in ("train", "validation", "test")
    }
    track(grouped_root / "manifest.json")
    track(grouped_root / "row_assignments.csv")
    track(ROOT / "reports/kc1_grouped_sensitivity/protocol.json")
    for name in ("pyproject.toml", "uv.lock", "protocols/protocol_v1_spec.md"):
        track(ROOT / name)
    track(Path(__file__))
    for path in (ROOT / "baselines").rglob("*.py"):
        track(path)
    for path in (ROOT / "baselines/configs").glob("*.json"):
        track(path)
    upstream = read_json(ROOT / "third_party/aideml/UPSTREAM.json")
    track(ROOT / "third_party/aideml/UPSTREAM.json")
    for name, expected in upstream["files"].items():
        path = ROOT / "third_party/aideml" / name
        require(digest(path) == expected, f"Upstream source drift: {name}")
        track(path)
    for name in (
        "audit_selected_solutions.py",
        "audit_kc1_duplicates.py",
        "run_kc1_grouped_sensitivity.py",
    ):
        track(ROOT / "scripts" / name)
    for path in (ROOT / "scripts/tests").rglob("*.py"):
        track(path)
    selected_programs = {}
    for policy in BASELINES:
        selected_programs[policy] = track(
            ROOT / "runs/kc1_grouped_sensitivity/sources" / f"{policy}.py"
        )
        track(PILOT / "evaluation/kc1" / policy / "seed42/best_solution.py")
    schedules = {}
    for task in TASKS:
        path = PILOT / "frozen_schedules" / f"exclude_{task}" / "frozen_schedule.json"
        saved = read_json(path)
        require(saved["experiment"] == config, f"Schedule config mismatch: {task}")
        require(
            original[task]["source_sha256"] not in saved["development_source_sha256"],
            f"Target leakage in schedule: {task}",
        )
        require(len(saved["evidence"]) == 18, f"Expected 18 development cells: {task}")
        for record in saved["evidence"]:
            evidence = ROOT / record["path"]
            require(
                digest(evidence) == record["sha256"],
                f"Schedule evidence drift: {evidence}",
            )
            track(evidence)
        schedules[task] = {
            "source": track(path),
            "snapshot": f"frozen_schedules/{task}.json",
            "weights": saved["weights"],
        }
    # All inputs are checked before the new version directory is created.
    output.mkdir(parents=True)
    (output / "frozen_schedules").mkdir()
    (output / "historical").mkdir()
    shutil.copyfile(config_source, output / "agent_config.json")
    shutil.copyfile(candidates_source, output / "schedule_candidates.json")
    shutil.copyfile(ROOT / "protocols/protocol_v1_spec.md", output / "PROTOCOL.md")
    for task, schedule in schedules.items():
        shutil.copyfile(ROOT / schedule["source"], output / schedule["snapshot"])
    shutil.copyfile(
        PILOT / "report.json", output / "historical/original_pilot_report.json"
    )
    shutil.copyfile(
        ROOT / "reports/kc1_grouped_sensitivity/results.json",
        output / "historical/grouped_sensitivity_results.json",
    )
    write_json(output / "grouped_protocol.json", grouped)
    protocol = {
        "schema_version": 1,
        "protocol_id": "midterm_v1",
        "freeze_date": "2026-10-29",
        "timing": "Post-pilot and post-sensitivity freeze; not a preregistration of existing outcomes",
        "observed_before_freeze": [
            "12 original single-seed agent evaluation outcomes",
            "54 successful schedule-development runs and historical recovery attempts",
            "selected-program and KC1 duplicate audits",
            "four frozen-program grouped sensitivity outcomes",
        ],
        "agent": {
            "config": config,
            "evaluation_seeds": [42],
            "development_seeds": [42, 43, 44],
            "provider_timeout_seconds": 120,
            "sdk_retries": 0,
            "temperature": "provider default; not sent",
            "remote_sampling_seed": None,
            "upstream_commit": upstream["commit"],
            "new_tuning_authorized": False,
        },
        "tracks": {
            "original_agent_pilot": {
                "datasets": original,
                "policies": list(BASELINES),
                "result_interpretation": "single-seed preliminary original-split comparison",
            },
            "grouped_frozen_program_sensitivity": {
                "data_root": relative(grouped_root),
                "files": grouped_files,
                "primary_metric": "accuracy",
                "maximize": True,
                "target": "defects",
                "model_seed": 42,
                "partition": grouped["split_algorithm"],
                "fold_assignment": grouped["fold_assignment"],
                "source_programs": selected_programs,
                "agent_search": False,
                "llm_calls": 0,
                "new_llm_tokens": 0,
                "test_exposure_limit": grouped["test_limit"],
            },
        },
        "schedule_candidates": candidates,
        "frozen_schedules": schedules,
        "schedule_selection": {
            "rule": "lowest mean within-development-task/seed rank; average tied ranks; lexical JSON weights break ties",
            "development_scope": "other two original datasets for each target",
            "reuse_existing": True,
            "candidate_count": 3,
        },
        "allocation": {
            "budget_unit": "all generation input + output tokens; cached input counted fully",
            "uniform_allowance": 5000,
            "carry": "forward only; no borrowing; final unused balance expires",
            "fixed_rounding": "largest remainder; iteration index breaks fractional ties",
            "partial_attempts_consume_tokens_and_iteration": True,
            "require_completed_feedback_for_selection": True,
        },
        "metrics": {
            "primary_locked": True,
            "classification_positive_labels": {"credit_g": "bad", "kc1": True},
            "secondary_classification": [
                "balanced_accuracy",
                "positive_precision",
                "positive_recall",
                "positive_f1",
                "confusion_matrix",
                "training_majority_reference",
            ],
            "grouped_secondary": ["feature_group_weighted_accuracy"],
            "selection": "best completed nonbuggy validation-scored node; pinned upstream tie behavior",
            "final_scoring": "independent evaluator; feature-only queries; no train+validation refit; no test-based selection",
            "repetitions": "n=1; descriptive comparisons; no significance or stability claims",
        },
        "prospective_failure_policy": {
            "whole_run_restarts": 0,
            "sdk_retries": 0,
            "execution_failures": "upstream debug only within original run cap and iteration limit",
            "api_or_runner_error": "stop cell, retain all artifacts and costs, report failure",
            "unknown_provider_usage": "retain reservation and flag unknown; exclude exact-budget scored comparison; include failure and costs",
            "no_valid_solution": "report failure and N/A, no silent omission or numeric zero substitution",
            "normal_stopping": "budget_exhausted, iteration_limit or agent_stopped may retain a valid completed solution",
            "infrastructure_recovery": "requires documented amendment before rerun; preserve all attempts and costs",
            "historical_retries": "predate freeze; preserve and disclose, not retroactively compliant",
        },
        "amendment_required_for": [
            "changed split/grouping/labels",
            "changed primary metric",
            "changed model/budget/limits",
            "new schedule candidates or retuning",
            "code fixes or new method implementation",
            "new evaluation seed",
            "whole-run restart",
        ],
        "limitations": [
            "original KC1 splits have exact feature overlap",
            "grouped sensitivity programs were selected using earlier source-data partitions",
            "known selected-program audit caveats persist",
            "generic baseline CLI is not automatically gated by verifier",
            "hashes detect drift but are not externally signed timestamps",
        ],
        "runtime_versions": runtime_versions(),
    }
    write_json(output / "protocol.json", protocol)
    records = {relative(path): file_record(path) for path in sorted(external)}
    snapshots = {
        relative(path): file_record(path)
        for path in sorted(output.rglob("*"))
        if path.is_file()
    }
    write_json(
        output / "checksums.json",
        {"external_files": records, "frozen_files": snapshots},
    )
    (output / "checksums.sha256").write_text(
        digest(output / "checksums.json") + "  checksums.json\n"
    )
    print(json.dumps(verify(output), indent=2))


def verify(output):
    expected = (output / "checksums.sha256").read_text().split()[0]
    require(digest(output / "checksums.json") == expected, "Checksum inventory changed")
    inventory = read_json(output / "checksums.json")
    errors = verify_file_map(ROOT, inventory["external_files"]) + verify_file_map(
        ROOT, inventory["frozen_files"]
    )
    require(not errors, "\n".join(errors))
    protocol = read_json(output / "protocol.json")
    require(
        read_json(output / "agent_config.json") == protocol["agent"]["config"],
        "Frozen config disagrees",
    )
    require(
        read_json(output / "schedule_candidates.json")
        == protocol["schedule_candidates"],
        "Candidate set disagrees",
    )
    require(
        runtime_versions() == protocol["runtime_versions"],
        "Runtime package versions changed; restore frozen environment or amend protocol",
    )
    # Recheck actual split identities, not only seed metadata.
    import pandas as pd

    for task, desc in protocol["tracks"]["original_agent_pilot"]["datasets"].items():
        manifest = read_json(ROOT / desc["manifest"])
        row_sets = {key: set(rows) for key, rows in manifest["rows"].items()}
        require(
            sum(map(len, row_sets.values())) == len(set.union(*row_sets.values())),
            f"Source row overlap: {task}",
        )
        for split, path in desc["files"].items():
            require(
                len(pd.read_csv(ROOT / path)) == desc["split_rows"][split],
                f"Split size mismatch: {task}/{split}",
            )
        schedule = read_json(output / protocol["frozen_schedules"][task]["snapshot"])
        require(
            schedule["weights"] == protocol["frozen_schedules"][task]["weights"],
            f"Schedule drift: {task}",
        )
        require(
            desc["source_sha256"] not in schedule["development_source_sha256"],
            f"Development leakage: {task}",
        )
    grouped = protocol["tracks"]["grouped_frozen_program_sensitivity"]
    frames = {
        split: pd.read_csv(ROOT / path) for split, path in grouped["files"].items()
    }
    keys = {
        split: set(map(tuple, frame.drop(columns="defects").to_numpy()))
        for split, frame in frames.items()
    }
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        require(not keys[a] & keys[b], f"Grouped feature overlap: {a}/{b}")
    return {
        "protocol": protocol["protocol_id"],
        "conformant": True,
        "external_files_verified": len(inventory["external_files"]),
        "frozen_files_verified": len(inventory["frozen_files"]),
        "grouped_feature_overlap": 0,
        "llm_calls": 0,
    }


def check_result(output, path):
    verify(output)
    protocol, record = read_json(output / "protocol.json"), read_json(path)
    errors = []

    def check(condition, message):
        if not condition:
            errors.append(message)

    task, policy = record.get("task"), record.get("baseline")
    datasets = protocol["tracks"]["original_agent_pilot"]["datasets"]
    check(task in datasets, "Task is outside original-pilot track")
    check(policy in BASELINES, "Policy requires a protocol amendment")
    check(record.get("role") == "evaluation", "Not an evaluation result")
    check(
        record.get("seed") in protocol["agent"]["evaluation_seeds"],
        "Evaluation seed changed",
    )
    check(
        record.get("experiment") == protocol["agent"]["config"],
        "Model/budget/iteration/config mismatch",
    )
    check(
        record.get("upstream_commit") == protocol["agent"]["upstream_commit"],
        "Upstream commit mismatch",
    )
    check(
        record.get("status")
        in ("budget_exhausted", "iteration_limit", "agent_stopped"),
        "Run stopped with an error or unsupported status",
    )
    check(record.get("error") is None, "Run has an error")
    check(
        record.get("usage_exact") is True and record.get("within_budget") is True,
        "Unknown usage or cap violation",
    )
    check(
        record.get("total_tokens") == 50000
        and 0 <= record.get("tokens_used", -1) <= 50000,
        "Invalid total token accounting",
    )
    check(
        0
        <= record.get("completed_iterations", -1)
        <= record.get("attempted_iterations", -1)
        <= 10,
        "Attempt/completion limit mismatch",
    )
    value = record.get("best_validation_metric")
    check(
        isinstance(value, (int, float)) and math.isfinite(value),
        "No finite valid-solution metric; report N/A",
    )
    if task in datasets:
        desc = datasets[task]
        check(
            record.get("source_sha256") == desc["source_sha256"], "Raw source differs"
        )
        check(
            record.get("split_manifest_sha256") == digest(ROOT / desc["manifest"]),
            "Split differs",
        )
        check(
            record.get("metric") == desc["primary_metric"]
            and record.get("maximize") == desc["maximize"],
            "Primary metric or direction changed",
        )
        if isinstance(value, (int, float)):
            check(
                0 <= value <= 1 if desc["maximize"] else value >= 0,
                "Primary metric out of range",
            )
        if policy == "fixed_schedule":
            check(
                record.get("weights") == protocol["frozen_schedules"][task]["weights"],
                "Frozen schedule changed",
            )
    source_path = path.parent / "best_solution.py"
    journal_path, ledger_path = (
        path.parent / "journal.json",
        path.parent / "tokens.jsonl",
    )
    check(
        source_path.exists() and journal_path.exists(),
        "Missing selected solution or journal",
    )
    if source_path.exists() and journal_path.exists():
        check(
            any(
                node["code"] == source_path.read_text() and not node["is_buggy"]
                for node in read_json(journal_path)
            ),
            "Selected source is not a completed nonbuggy journal node",
        )
    check(ledger_path.exists(), "Missing token ledger")
    if ledger_path.exists():
        events = [
            json.loads(line)
            for line in ledger_path.read_text().splitlines()
            if line.strip()
        ]
        cumulative = 0
        for event in events:
            charge, iteration = (
                event.get("charged_tokens", -1),
                event.get("iteration", -1),
            )
            check(
                event.get("usage_known") is True,
                "Token ledger contains unknown provider usage",
            )
            check(charge >= 0 and 0 <= iteration < 10, "Invalid charge or iteration")
            cumulative += charge
            check(
                event.get("cumulative_tokens") == cumulative,
                "Non-additive token ledger",
            )
            ceiling = 50000
            if policy == "equal_allocation":
                ceiling = 5000 * (iteration + 1)
            elif policy == "fixed_schedule" and task in datasets:
                if str(ROOT) not in sys.path:
                    sys.path.insert(0, str(ROOT))
                from baselines.fixed_schedule import FixedSchedule

                ceiling = FixedSchedule(
                    protocol["frozen_schedules"][task]["weights"]
                ).ceiling(iteration, 50000, 10)
            check(cumulative <= ceiling, "Cumulative usage exceeds policy allowance")
        check(cumulative == record.get("tokens_used"), "Result/ledger usage mismatch")
    return {
        "protocol": protocol["protocol_id"],
        "result": relative(path),
        "accounting_and_config_eligible": not errors,
        "errors": errors,
        "scope": "Configuration/accounting checks, not a scientific-validity or all-input program-compliance certificate",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "verify", "check-result"))
    parser.add_argument("--protocol", type=Path, default=DEFAULT)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    output = args.protocol.resolve()
    if args.command == "freeze":
        freeze(output)
    elif args.command == "verify":
        print(json.dumps(verify(output), indent=2))
    else:
        parser.error("--result is required") if args.result is None else None
        outcome = check_result(output, args.result.resolve())
        print(json.dumps(outcome, indent=2))
        if not outcome["accounting_and_config_eligible"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
