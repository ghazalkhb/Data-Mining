"""Summarize the offline validation selection experiment."""
import pandas as pd

from audit_original_candidates import BANDS, HOUSING, OUT, PROJECT, ROOT, TASKS

LABELS = {HOUSING: "California Housing", "credit_g": "German Credit", "kc1": "KC1"}


def display(task, metric, value):
    return f"{value:.4f}" if task == HOUSING else f"{value:.2%}"


def main():
    runs = pd.read_csv(OUT / "holdout_comparison.csv")
    audit = pd.read_csv(OUT / "validation_candidates.csv")
    protocol = pd.read_json(OUT / "frozen_validation_choices.json")
    lines = [
        "# Candidate selection on the original datasets", "",
        "This offline comparison uses the same candidate programs from each agent run. "
        "German Credit and KC1 select by validation balanced accuracy. California Housing selects "
        f"by mean RMSE over four target-price bands. Band boundaries are training quartiles "
        f"{', '.join(f'{b:.5g}' for b in BANDS)} in units of $100,000. Each band contributes equally. "
        "We also report standard pooled RMSE. The held-out set was opened after selection. "
        "All original test splits had been used in earlier reporting, so these are exploratory results.", "",
        f"The audit considered {len(audit)} completed journal entries and scored "
        f"{audit.status.eq('scored').sum()} on validation. The original selected program replayed "
        f"on validation in {len(protocol)} of the {audit.groupby(['dataset','budget','policy']).ngroups} "
        "runs with candidate logs. All use agent seed 42. At 50k, the available policies are capped AIDE, "
        "equal allocation, fixed schedule, budget-aware prompting, and three-state feedback. At 100k, "
        "the first four are available. The original B5, ZEBRA, SELA and full gated runs lack local "
        "candidate-level logs, so their historical scores are outside the paired comparison.", "",
        "## Mean held-out results by dataset and budget", "",
        "| Dataset and budget | Comparable runs | Selections changed | Task metric, old → new | Standard metric, old → new | Positive recall, old → new |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (task, budget), group in runs.groupby(["dataset", "budget"], sort=False):
        special, standard = ("mean_band_rmse", "rmse") if task == HOUSING else ("balanced_accuracy", "accuracy")
        paired = group.dropna(subset=[f"original_{special}", f"new_{special}"])

        def pair(metric):
            if paired.empty:
                return "—"
            a, b = (paired[f"{r}_{metric}"].mean() for r in ("original", "new"))
            return f"{display(task, metric, a)} → {display(task, metric, b)}"

        lines.append(f"| {LABELS[task]} · {budget:,} | {len(paired)}/{len(group)} | "
                     f"{(paired.original_node != paired.new_node).sum()} | {pair(special)} | "
                     f"{pair(standard)} | {pair('positive_recall') if task != HOUSING else '—'} |")

    lines.extend(["", "## Individual held-out comparisons", "",
                  "| Dataset and budget | Policy | Changed selection | Task metric, old → new | Standard metric, old → new |",
                  "| --- | --- | --- | ---: | ---: |"])
    for _, row in runs.iterrows():
        task = row.dataset
        special, standard = ("mean_band_rmse", "rmse") if task == HOUSING else ("balanced_accuracy", "accuracy")

        def row_pair(metric):
            return " → ".join(display(task, metric, row[f"{r}_{metric}"])
                              if pd.notna(row[f"{r}_{metric}"]) else "—" for r in ("original", "new"))
        lines.append(f"| {LABELS[task]} · {row.budget:,} | {row.policy} | "
                     f"{'Yes' if row.original_node != row.new_node else 'No'} | {row_pair(special)} | {row_pair(standard)} |")
    lines.extend(["", "[Validation audit](validation_candidates.csv) · [Frozen choices](frozen_validation_choices.json) · "
                  "[Held-out comparisons](holdout_comparison.csv) · [Protocol](audit_protocol.json)"])
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
