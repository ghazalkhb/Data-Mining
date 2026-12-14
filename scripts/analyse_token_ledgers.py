"""Token audit of AIDE-based runs: completed vs aborted attempts, step cost, waste.

Reads only run logs (attempts.json, journal.json, tokens.jsonl, result.json and,
when present, gated_decisions.json / three_state_decisions.json). No LLM calls, no
test data. Works for any policy folder laid out as
<runs>/evaluation/<task>/<policy>/seed<k>/.

    uv run python scripts/analyse_token_ledgers.py --runs runs/gated_feedback_50k_v2 \\
        --output reports/gated_feedback_50k_test_v2/token_audit.md
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.three_state_feedback.policy import partial_metric

METRIC = {"california_housing": "rmse", "credit_g": "accuracy", "kc1": "accuracy"}


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def audit(run):
    attempts = read(run / "attempts.json") or []
    journal = read(run / "journal.json") or []
    result = read(run / "result.json") or {}
    events = [json.loads(line) for line in (run / "tokens.jsonl").read_text().splitlines() if line.strip()]
    completed = [a["tokens_used"] for a in attempts if a.get("status") == "completed"]
    aborted = [a["tokens_used"] for a in attempts if a.get("status") != "completed" and a.get("tokens_used", 0) > 0]
    skipped = sum(1 for a in attempts if a.get("status") != "completed" and a.get("tokens_used", 0) == 0)
    used = result.get("tokens_used", sum(e["charged_tokens"] for e in events))
    decisions = read(run / "gated_decisions.json") or []
    metric = METRIC.get(result.get("task"), "accuracy")
    scored_aborts = [a for a in attempts if a.get("status") == "allowance_exhausted" and a.get("tokens_used", 0) > 0
                     and partial_metric(a, metric) is not None]
    return {
        "run": str(run),
        "policy": result.get("baseline"),
        "task": result.get("task"),
        "total_tokens": result.get("total_tokens"),
        "tokens_used": used,
        "ledger_reconciles": sum(e["charged_tokens"] for e in events) == used,
        "completed_steps": len(completed),
        "aborted_attempts": len(aborted),
        "skipped_attempts": skipped,
        "aborted_with_printed_score": len(scored_aborts),
        "tokens_in_completed_steps": sum(completed),
        "tokens_in_aborted_attempts": sum(aborted),
        "waste_share_of_used": round(sum(aborted) / used, 4) if used else None,
        "step_cost_min": min(completed) if completed else None,
        "step_cost_max": max(completed) if completed else None,
        "step_costs": completed,
        "stages_reached": dict(Counter(n.get("stage") for n in journal)),
        "buggy_nodes": sum(1 for n in journal if n.get("is_buggy")),
        "gate_bindings": dict(Counter(d["binding"] for d in decisions)) if decisions else None,
    }


def main(runs, output):
    rows = [audit(p) for p in sorted(Path(runs).glob("evaluation/*/*/seed*")) if (p / "attempts.json").exists()]
    lines = [f"# Token audit: {runs}", "",
             ("Waste = tokens spent in attempts that stopped before producing a scored node "
             "(budget aborts), as a share of tokens used. From run logs only; no LLM calls."), "",
             "| Dataset | Policy | Tokens used / budget | Completed steps | Aborted (with printed score) | Skipped | Waste | Step cost range | Stages | Ledger |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |"]
    for r in rows:
        cost = f"{r['step_cost_min']:,}–{r['step_cost_max']:,}" if r["step_costs"] else "N/A"
        waste = f"{r['waste_share_of_used']:.0%}" if r["waste_share_of_used"] is not None else "N/A"
        stages = ", ".join(f"{k} {v}" for k, v in r["stages_reached"].items()) or "none"
        lines.append(f"| {r['task']} | {r['policy']} | {r['tokens_used']:,} / {r['total_tokens']:,} | {r['completed_steps']} | "
                     f"{r['aborted_attempts']} ({r['aborted_with_printed_score']}) | {r['skipped_attempts']} | {waste} | {cost} | {stages} | "
                     f"{'reconciles' if r['ledger_reconciles'] else 'MISMATCH'} |")
    if any(r["gate_bindings"] for r in rows):
        lines += ["", "## Which rule set each ceiling (gated_feedback)", ""]
        for r in rows:
            if r["gate_bindings"]:
                lines.append(f"- {r['task']}: " + ", ".join(f"{k} {v}" for k, v in r["gate_bindings"].items()))
    text = "\n".join(lines) + "\n"
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(text)
        Path(output).with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.runs, args.output)
