"""Rebuild the 50k report tables from the bundled scoring records and run logs."""
import csv
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
POLICIES = {
    "aide_capped": "Capped AIDE (B1)",
    "feedback_heuristic": "Original feedback heuristic (B5)",
    "three_state_feedback": "Three-state feedback only",
    "gated_feedback": "Full gated allocator",
}
METRICS = {"california_housing": "rmse", "credit_g": "accuracy", "kc1": "accuracy"}
RUNS_WITH_LOGS = {"aide_capped", "three_state_feedback"}


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_runs():
    budget = read(ROOT / "sources" / "agent_config.json")["total_tokens"]
    for policy in POLICIES:
        source = ROOT / "sources" / policy
        result = read(source / "results.json")
        plan_path = source / "evaluation_plan.json"
        plan = read(plan_path)
        require(sha256(plan_path.read_bytes()).hexdigest() == result["evaluation_plan_sha256"],
                f"Evaluation plan hash mismatch for {policy}")
        require(plan.get("budget", budget) == budget, f"Unexpected budget for {policy}")
        scores = [row for row in result["results"] if row["baseline"] == policy]
        require(len(scores) == len(METRICS) and {r["task"] for r in scores} == METRICS.keys(),
                f"Missing or duplicate scoring records for {policy}")
        by_task = {row["task"]: row for row in scores}
        for task, metric in METRICS.items():
            score = by_task[task]
            require(score.get("scoring", score["status"]) == "completed",
                    f"Held-out scoring did not complete for {policy}/{task}")
            has_logs = policy in RUNS_WITH_LOGS
            if has_logs:
                run = ROOT / "runs" / policy / task
                record = read(run / "result.json")
                attempts = read(run / "attempts.json")
                ledger = [json.loads(line) for line in (run / "tokens.jsonl").read_text().splitlines()]
                seed = record["seed"]
                spend = record["tokens_used"]
                completed = record["completed_iterations"]
                started = record["attempted_iterations"]
                score_spend = score.get("agent_tokens", score.get("original_agent_tokens"))
                require(record["total_tokens"] == budget and spend == score_spend
                        and sum(row["charged_tokens"] for row in ledger) == spend,
                        f"Token accounting mismatch for {policy}/{task}")
                require(len(attempts) == started
                        and sum(row["status"] == "completed" for row in attempts) == completed,
                        f"Attempt count mismatch for {policy}/{task}")
            else:
                seed = int(Path(score["run"]).name.removeprefix("seed"))
                spend = score["agent_tokens"]
                completed = score["completed_iterations"]
                started = score["attempted_iterations"]
            require(seed == 42 and 0 <= completed <= started <= 10 and 0 <= spend <= budget,
                    f"Unexpected settings or counts for {policy}/{task}")
            yield {
                "policy": policy, "dataset": task, "seed": seed, "budget_tokens": budget,
                "tokens_spent": spend, "completed_attempts": completed, "started_attempts": started,
                "held_out_metric": metric, "held_out_score": score["metrics"]["test"][metric],
                "evidence": "run logs and scoring record" if has_logs else "scoring record",
            }


def write_tables(rows):
    with (ROOT / "runs_50k.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Main results at 50,000 tokens", "",
        "Each cell gives the held-out score and completed attempts out of attempts started. "
        "One run per policy and dataset, seed 42.", "",
        "| Policy | California Housing RMSE ↓ | German Credit accuracy ↑ | KC1 accuracy ↑ |",
        "| --- | ---: | ---: | ---: |",
    ]
    for policy, label in POLICIES.items():
        cells = []
        for row in rows:
            if row["policy"] == policy:
                value = row["held_out_score"]
                score = f"{value:.4f}" if row["held_out_metric"] == "rmse" else f"{value:.2%}"
                cells.append(f"{score} · {row['completed_attempts']}/{row['started_attempts']}")
        lines.append("| " + " | ".join([label, *cells]) + " |")
    (ROOT / "main_results_50k.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    rows = list(load_runs())
    write_tables(rows)
    print(f"Rebuilt runs_50k.csv ({len(rows)} runs) and main_results_50k.md")
