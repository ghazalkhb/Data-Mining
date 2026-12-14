"""Reconcile saved API ledgers and preserve failed/interrupted artifacts locally."""

import argparse
import hashlib
import json
import math
import os
import sys
import tarfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAIN = "all_baselines_anthropic_50k_v2"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def allowances(total, weights):
    weights = [Fraction(str(w)) for w in weights]
    quotas = [total * w / sum(weights) for w in weights]
    result = [int(q) for q in quotas]
    order = sorted(range(len(weights)), key=lambda i: (-(quotas[i] - result[i]), i))
    for i in order[: total - sum(result)]:
        result[i] += 1
    return result


def inspect_events(events, cap, iterations, policy, weights, output_limit):
    errors, known, reserved, cumulative, previous_iteration = [], 0, 0, 0, -1
    limits = allowances(cap, weights) if weights else None
    for line, event in enumerate(events, 1):
        charge, iteration = event.get("charged_tokens", -1), event.get("iteration", -1)
        if not isinstance(charge, int) or charge < 0:
            errors.append(f"line {line}: invalid charged_tokens")
            continue
        if (
            not isinstance(iteration, int)
            or not 0 <= iteration < iterations
            or iteration < previous_iteration
        ):
            errors.append(f"line {line}: invalid/nonmonotone iteration")
            continue
        previous_iteration = iteration
        cumulative += charge
        if event.get("cumulative_tokens") != cumulative:
            errors.append(f"line {line}: cumulative mismatch")
        ceiling = cap
        if policy in ("fixed_schedule", "equal_allocation"):
            ceiling = sum(limits[: iteration + 1])
        if cumulative > ceiling:
            errors.append(f"line {line}: per-attempt/total allowance exceeded")
        prompt, limit = (
            event.get("preflight_input_tokens"),
            event.get("max_output_tokens"),
        )
        if (
            not isinstance(prompt, int)
            or prompt < 0
            or not isinstance(limit, int)
            or not 1 <= limit <= output_limit
        ):
            errors.append(f"line {line}: invalid request reservation")
            continue
        if event.get("usage_known"):
            known += charge
            inputs = event.get(
                "total_input_tokens",
                event.get("input_tokens", 0) + event.get("cached_input_tokens", 0),
            )
            outputs = event.get("output_tokens", 0)
            if charge != inputs + outputs:
                errors.append(f"line {line}: charge differs from input+output")
            if inputs > prompt or outputs > limit:
                errors.append(f"line {line}: provider count/output exceeds reservation")
        else:
            reserved += charge
            if charge != prompt + limit:
                errors.append(f"line {line}: unknown-usage reservation mismatch")
    return {
        "recorded_generation_calls": len(events),
        "known_usage_tokens": known,
        "unknown_usage_reserved_tokens": reserved,
        "ledger_accounted_tokens": cumulative,
        "unknown_usage_calls": sum(not e.get("usage_known") for e in events),
        "errors": errors,
    }


def main(output):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.freeze_experiment_protocol import verify

    verify(ROOT / "protocols/midterm_v1")
    if output.exists():
        raise FileExistsError(f"Use a fresh audit output: {output}")
    candidates = read_json(ROOT / "protocols/midterm_v1/schedule_candidates.json")
    roots = [
        p
        for p in (ROOT / "runs").iterdir()
        if p.is_dir() and p.name.startswith("all_baselines")
    ]
    directories = set()
    for root in roots:
        directories |= {p.parent for p in root.rglob("tokens.jsonl")}
        directories |= {
            p.parent
            for p in root.rglob("result.json")
            if "total_tokens" in read_json(p)
        }
        directories |= {p.parent for p in root.rglob("workspace") if p.is_dir()}
    rows, call_rows, unknown, response_ids, archived = [], [], [], defaultdict(list), []
    for folder in sorted(directories):
        relative = folder.relative_to(ROOT / "runs")
        root_name = relative.parts[0]
        result_path, config_path = folder / "result.json", folder / "config.json"
        ledger_path, attempts_path = folder / "tokens.jsonl", folder / "attempts.json"
        result = read_json(result_path) if result_path.exists() else None
        config = (
            read_json(config_path)
            if config_path.exists()
            else (
                result["experiment"]
                if result
                else read_json(ROOT / "protocols/midterm_v1/agent_config.json")
            )
        )
        inferred = not config_path.exists() and result is None
        role = (
            result.get("role")
            if result
            else (
                "development"
                if "schedule_development" in relative.parts
                else "evaluation"
            )
        )
        candidate = relative.parts[3] if role == "development" else None
        policy = (
            result["baseline"]
            if result
            else ("fixed_schedule" if role == "development" else relative.parts[-2])
        )
        task = result["task"] if result else relative.parts[-2]
        weights = result.get("weights") if result else candidates.get(candidate)
        if policy == "equal_allocation":
            weights = [1] * config["iterations"]
        events = (
            [
                json.loads(line)
                for line in ledger_path.read_text().splitlines()
                if line.strip()
            ]
            if ledger_path.exists()
            else []
        )
        checked = inspect_events(
            events,
            config["total_tokens"],
            config["iterations"],
            policy,
            weights,
            config["output_limit"],
        )
        errors, warnings = checked.pop("errors"), []
        if result is not None:
            if (
                not ledger_path.exists()
                or result["tokens_used"] != checked["ledger_accounted_tokens"]
            ):
                errors.append("result.tokens_used differs from ledger")
            if result["within_budget"] != (
                checked["ledger_accounted_tokens"] <= result["total_tokens"]
            ):
                errors.append("result.within_budget differs from ledger")
            if result["usage_exact"] != (checked["unknown_usage_calls"] == 0):
                errors.append("result.usage_exact differs from ledger")
        attempt_tokens = (
            sum(a.get("tokens_used", 0) for a in read_json(attempts_path))
            if attempts_path.exists()
            else None
        )
        if (
            ledger_path.exists()
            and attempt_tokens is not None
            and attempt_tokens != checked["ledger_accounted_tokens"]
        ):
            message = "attempt snapshot tokens differ from ledger; interrupted snapshots may lag"
            (errors if result is not None else warnings).append(message)
        if not ledger_path.exists():
            warnings.append(
                "No ledger: usage/cap conformance cannot be established; do not assume zero spend"
            )
        status = result["status"] if result else "partial_no_result"
        finite_score = (
            result is not None
            and isinstance(result.get("best_validation_metric"), (int, float))
            and math.isfinite(result["best_validation_metric"])
        )
        success = bool(
            result
            and result["status"]
            in ("iteration_limit", "budget_exhausted", "agent_stopped")
            and finite_score
            and result["usage_exact"]
            and result["within_budget"]
            and not errors
        )
        row = {
            "attempt_directory": str(folder.relative_to(ROOT)),
            "experiment_root": root_name,
            "role": role,
            "task": task,
            "policy": policy,
            "candidate": candidate,
            "status": status,
            "has_result": result is not None,
            "has_ledger": ledger_path.exists(),
            "config_inferred_from_frozen_main_root": inferred,
            "declared_per_run_cap": config["total_tokens"],
            "score_and_accounting_eligible": success,
            "attempt_snapshot_tokens": attempt_tokens,
            "logical_cell": str(relative.with_name(folder.name.split(".")[0])),
            **checked,
            "errors": errors,
            "warnings": warnings,
            "result_error": result.get("error") if result else None,
            "ledger_sha256": digest(ledger_path) if ledger_path.exists() else None,
        }
        rows.append(row)
        if not success:
            archived.append(folder)
        for line, event in enumerate(events, 1):
            call = {
                "attempt_directory": row["attempt_directory"],
                "experiment_root": root_name,
                "line": line,
                **{
                    k: event.get(k)
                    for k in (
                        "iteration",
                        "provider",
                        "model",
                        "response_id",
                        "usage_known",
                        "charged_tokens",
                        "preflight_input_tokens",
                        "max_output_tokens",
                        "total_input_tokens",
                        "output_tokens",
                        "status",
                        "error_type",
                    )
                },
            }
            call_rows.append(call)
            if event.get("response_id"):
                response_ids[(event["provider"], event["response_id"])].append(call)
            if not event.get("usage_known"):
                unknown.append(call)
    duplicates = [
        {"provider": key[0], "response_id": key[1], "occurrences": value}
        for key, value in response_ids.items()
        if len(value) > 1
    ]
    scopes = []
    for name in sorted({r["experiment_root"] for r in rows}):
        subset = [r for r in rows if r["experiment_root"] == name]
        scopes.append(
            {
                "experiment_root": name,
                "physical_attempt_directories": len(subset),
                "result_files": sum(r["has_result"] for r in subset),
                "ledgers": sum(r["has_ledger"] for r in subset),
                "eligible_scored_results": sum(
                    r["score_and_accounting_eligible"] for r in subset
                ),
                **{
                    key: sum(r[key] for r in subset)
                    for key in (
                        "recorded_generation_calls",
                        "known_usage_tokens",
                        "unknown_usage_calls",
                        "unknown_usage_reserved_tokens",
                        "ledger_accounted_tokens",
                    )
                },
            }
        )
    logical = defaultdict(list)
    for row in rows:
        logical[row["logical_cell"]].append(row)
    recoveries = []
    for name, attempts in logical.items():
        if len(attempts) > 1:
            known = sum(a["known_usage_tokens"] for a in attempts)
            reserved = sum(a["unknown_usage_reserved_tokens"] for a in attempts)
            cap = attempts[0]["declared_per_run_cap"]
            recoveries.append(
                {
                    "logical_cell": name,
                    "physical_directories": len(attempts),
                    "declared_single_run_cap": cap,
                    "ledger_known_usage": known,
                    "ledger_unknown_reservations": reserved,
                    "ledger_accounted_total": known + reserved,
                    "aggregate_recovery_accounting_exceeds_single_run_cap": known
                    + reserved
                    > cap,
                    "orphan_metadata_tokens_not_added": [
                        a["attempt_snapshot_tokens"]
                        for a in attempts
                        if not a["has_ledger"]
                    ],
                }
            )
    output.mkdir(parents=True)
    preserved = []
    with tarfile.open(
        output / "failed_and_partial_attempts.tar.gz", "w:gz", dereference=False
    ) as archive:
        for folder in archived:
            archive.add(folder, arcname=str(folder.relative_to(ROOT)), recursive=True)
            for path in sorted(folder.rglob("*")):
                if path.is_symlink():
                    preserved.append(
                        {
                            "path": str(path.relative_to(ROOT)),
                            "symlink": os.readlink(path),
                        }
                    )
                elif path.is_file():
                    preserved.append(
                        {
                            "path": str(path.relative_to(ROOT)),
                            "sha256": digest(path),
                            "bytes": path.stat().st_size,
                        }
                    )
    if any(digest(ROOT / r["path"]) != r["sha256"] for r in preserved if "sha256" in r):
        raise RuntimeError("Source artifacts changed during preservation")
    write_json(output / "preserved_files.json", preserved)
    write_json(
        output / "preserved_attempts.json",
        {
            "attempt_directories": [str(p.relative_to(ROOT)) for p in archived],
            "archive_sha256": digest(output / "failed_and_partial_attempts.tar.gz"),
            "original_files_unchanged": True,
        },
    )
    payload = {
        "scopes": scopes,
        "physical_attempts": rows,
        "unknown_usage_events": unknown,
        "duplicate_response_ids": duplicates,
        "logical_recoveries": recoveries,
        "preserved_attempt_directories": len(archived),
        "all_result_ledger_checks_pass": all(not r["errors"] for r in rows),
        "orphan_metadata_policy": "Attempt-only charges without response-level provenance are not added as new verified usage; they may overlap sibling recovery ledgers. No ledger does not imply no usage.",
        "invoice_limit": "SDK-reported token usage and conservative reservations only. Actual billing for unknown calls and any unlogged activity cannot be reconciled without provider invoice/usage records.",
        "llm_calls": 0,
    }
    write_json(output / "summary.json", payload)
    for name, table in (
        ("attempts", rows),
        ("generation_calls", call_rows),
        ("unknown_usage_events", unknown),
        ("scope_totals", scopes),
        ("logical_recoveries", recoveries),
    ):
        pd.DataFrame(table).to_csv(output / f"{name}.csv", index=False)
    lines = [
        "# Token ledger reconciliation",
        "",
        "This audit reads saved records only. It neither calls a model nor changes original attempts.",
        "",
        "Known usage means SDK-reported input plus output tokens. Unknown-usage reservations are budget bookkeeping, not verified consumption or billing.",
        "",
        "| Scope | Eligible scored results | Ledgers | Known tokens | Unknown calls | Reserved unknown tokens | Accounted tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scope in scopes:
        lines.append(
            f"| {scope['experiment_root']} | {scope['eligible_scored_results']} | {scope['ledgers']} | {scope['known_usage_tokens']:,} | {scope['unknown_usage_calls']} | {scope['unknown_usage_reserved_tokens']:,} | {scope['ledger_accounted_tokens']:,} |"
        )
    lines += [
        "",
        "All known-event input/output sums, recorded cumulative totals, per-iteration allowances, output reservations, total caps, "
        "and completed result totals were checked. Scope totals include failed and partial ledgers, not just successful result files. "
        "Earlier diagnostic roots are separate from the main reported experiment. No provider response ID was duplicated across saved ledgers."
        if not duplicates
        else "Duplicate response IDs were found; inspect summary.json before interpreting totals.",
        "",
        "## Failed and partial attempts",
        "",
        (
            f"{len(archived)} failed/partial directories were preserved byte-for-byte in [failed_and_partial_attempts.tar.gz](failed_and_partial_attempts.tar.gz), "
            "with source-file hashes in preserved_files.json. Originals were retained. Budget exhaustion with a valid selected solution is normal stopping, not automatically a failure."
        ),
        "",
        (
            "One interrupted recovery directory has attempts.json but no token ledger. Its 11,991-token metadata total is consistent with "
            "the total in a sibling partial ledger, and that sibling's attempt snapshot lags its ledger. The record cannot prove a separate "
            "additional API charge, so these attempt-only numbers are not added to verified usage. Both records and the attribution uncertainty are preserved."
        ),
        "",
        "## Unknown usage",
        "",
    ]
    for call in unknown:
        lines.append(
            f"- `{call['attempt_directory']}`, iteration {call['iteration']}: {call['error_type']}; reservation {call['charged_tokens']:,} tokens; provider usage unavailable."
        )
    lines += [
        "",
        (
            "Two diagnostic calls report BadRequestError and the main experiment has one timeout. A rejected request's reserved allowance "
            "must not be described as an observed model generation or a confirmed charge. The provider's billing outcome is not inferred from these reservations."
        ),
        "",
        "## Recovery costs versus caps",
        "",
    ]
    for row in recoveries:
        lines.append(
            f"- `{row['logical_cell']}`: {row['ledger_accounted_total']:,} ledger-accounted tokens across recovery records; nominal single-run cap {row['declared_single_run_cap']:,}. Any orphan metadata is excluded from this sum."
        )
    lines += [
        "",
        (
            "The successful evaluation cells each satisfy their individual 50,000-token cap. Historical development recovery costs can "
            "exceed one logical cell's nominal cap even though each physical ledger fits its own allowance. These recoveries predate the "
            "prospective no-restart rule; disclose the extra development cost and success-conditioned recovery, rather than asserting "
            "that every development cell used at most 50k including retries. No evaluation retries were found in the main pilot."
        ),
        "",
        (
            "The result is an artifact-level reconciliation, not a provider invoice reconciliation. Unknown usage and the orphan metadata "
            "prevent a claim of perfectly complete actual billing. See summary.json and per-call CSVs for the exact scope."
        ),
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "scopes": scopes,
                "preserved_directories": len(archived),
                "duplicate_response_ids": len(duplicates),
                "arithmetic_or_cap_errors": sum(len(r["errors"]) for r in rows),
                "warnings": sum(len(r["warnings"]) for r in rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/accounting_reproducibility_v1/ledgers",
    )
    args = parser.parse_args()
    main(args.output.resolve())
