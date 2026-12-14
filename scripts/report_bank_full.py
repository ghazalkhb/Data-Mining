"""Render the per-budget comparison from the saved Bank Marketing results."""
import csv
from statistics import mean

from run_bank_full import BUDGETS, POLICIES, REPORT, summarize


def main():
    summarize()
    with (REPORT / "results.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))

    lines = [
        "# Bank Marketing full comparison", "",
        "The nine approaches share one stratified Bank Marketing split with 8,238 test cases, "
        "and use agent seeds 101 and 102 at each budget. The primary selection metric is "
        "validation accuracy. The test evaluator reports accuracy and balanced accuracy. "
        "The training-majority classifier reaches 88.74% test accuracy and 50.00% balanced accuracy.",
        "", "B3 uses the previously selected front-loaded schedule at both budgets. B6 charges "
        "the ZEBRA controller call to its cap. B7 counts completed SELA simulations, while the "
        "other policies count completed AIDE attempts. SELA programs are replayed in the pinned "
        "SELA environment. When search stops early, the evaluator scores the best valid completed "
        "program when one exists and retains the stop status in the run-level results.", "",
    ]
    for budget in BUDGETS:
        lines.extend([
            f"## {budget:,}-token budget", "",
            "| Approach | Scored runs | Mean test accuracy | Mean balanced accuracy | "
            "Completed attempts or simulations (101 / 102) | Mean tokens charged |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for policy in POLICIES:
            group = [r for r in rows if r["policy"] == policy and int(r["budget"]) == budget]
            scored = [r for r in group if r["scoring"] == "completed"]
            charged = [int(r["tokens_used"]) for r in group if r["tokens_used"]]
            accuracy = f"{mean(float(r['accuracy']) for r in scored):.2%}" if scored else "—"
            balanced = f"{mean(float(r['balanced_accuracy']) for r in scored):.2%}" if scored else "—"
            attempts = " / ".join(r["completed_iterations"] or "—" for r in group)
            spend = f"{mean(charged):,.0f}" if charged else "—"
            lines.append(f"| {policy} | {len(scored)}/2 | {accuracy} | {balanced} | {attempts} | {spend} |")
        lines.append("")
    done = [r for r in rows if r["scoring"] != "pending"]
    scored = sum(r["scoring"] == "completed" for r in rows)
    lines.extend([
        f"{len(done)} of {len(rows)} cells have recorded outcomes and {scored} have held-out scores. "
        f"Recorded usage totals {sum(int(r['tokens_used']) for r in done if r['tokens_used']):,} tokens. "
        "Means use the scored runs. The accompanying CSV retains each seed and any error status.", "",
        "[Run-level results](results.csv) · [Evaluation plan](plan.json) · "
        "[Split details and seed-level 50k pilot](../bank_marketing_50k_v1/report.md)",
    ])
    (REPORT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
