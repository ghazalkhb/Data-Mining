"""Aggregate saved runs without an extra LLM call or API dependency."""

import json
from pathlib import Path

BASELINES = ("aide_capped", "equal_allocation", "fixed_schedule", "budget_aware")
TASKS = ("california_housing", "credit_g", "kc1")


def build_report(run_root, destination):
    root, destination = Path(run_root), Path(destination)
    runs = {}
    for path in root.rglob("result.json"):
        try:
            row = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if row.get("role") == "evaluation":
            runs.setdefault(row["task"], {}).setdefault(row["baseline"], []).append((path, row))

    rows = []
    lines = ["# Baseline run report", "", "Validation metrics come from AIDE feedback. These are not independent test scores.", "",
             "| Dataset | Baseline | Status | Validation metric | Tokens used / cap | Exact usage | Attempts |", "| --- | --- | --- | ---: | ---: |:---:|---:|"]
    for task in TASKS:
        for baseline in BASELINES:
            candidates = runs.get(task, {}).get(baseline, [])
            if not candidates:
                lines.append(f"| {task} | {baseline} | missing | — | — | — | — |")
                continue
            for path, row in sorted(candidates, key=lambda pair: pair[1].get("seed", 0)):
                value = row.get("best_validation_metric")
                value = f"{value:.6g}" if isinstance(value, (int, float)) else "—"
                lines.append(f"| {task} | {baseline} (seed {row.get('seed')}) | {row.get('status')} | {value} {row.get('metric','')} | {row.get('tokens_used')} / {row.get('total_tokens')} | {'yes' if row.get('usage_exact') else 'no'} | {row.get('completed_iterations')} / {row.get('experiment',{}).get('iterations')} |")
                rows.append({"path": str(path.relative_to(root)), **row})
    lines.extend(["", "## Fixed schedule selection", ""])
    for path in sorted(root.rglob("frozen_schedule.json")):
        try:
            frozen = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        lines.append(f"- `{path.relative_to(root)}`: weights {frozen['weights']}; development mean ranks `{json.dumps(frozen['mean_ranks'], sort_keys=True)}`.")
    if not any(root.rglob("frozen_schedule.json")):
        lines.append("No frozen schedule found.")
    lines.extend(["", "## Development tuning cost", ""])
    dev = []
    for path in root.rglob("result.json"):
        try:
            row = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if row.get("role") == "development":
            dev.append(row)
    completed_dev = [row for row in dev if row.get("status") != "error" and row.get("usage_exact")]
    failed_dev = [row for row in dev if row.get("status") == "error" or not row.get("usage_exact")]
    dev_calls, dev_known_tokens, dev_unknown_calls = 0, 0, 0
    for path in (root / "schedule_development").rglob("tokens.jsonl"):
        try:
            events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        except (OSError, json.JSONDecodeError):
            continue
        for event in events:
            dev_calls += 1
            if event.get("usage_known"):
                dev_known_tokens += event.get("charged_tokens", 0)
            else:
                dev_unknown_calls += 1
    lines.append(
        f"{len(completed_dev)} valid development runs; {len(failed_dev)} failed or interrupted result attempts were also saved. "
        f"Development call ledgers contain {dev_calls:,} API calls, with {dev_known_tokens:,} tokens of known usage "
        f"and {dev_unknown_calls} call(s) with unknown provider usage. This cost is separate from evaluation-run caps."
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path = destination.with_suffix(".json")
    json_path.write_text(json.dumps({"evaluation_runs": rows,
                                     "development_runs": len(completed_dev),
                                     "development_attempts": len(dev),
                                     "development_failed_attempts": len(failed_dev),
                                     "development_api_calls": dev_calls,
                                     "development_tokens": dev_known_tokens,
                                     "development_calls_usage_unknown": dev_unknown_calls}, indent=2) + "\n")
    return destination, json_path
