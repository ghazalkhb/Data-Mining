"""Summarize the Bank Marketing extension and check repeated feature patterns."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "prepared_data" / "bank_marketing"
REPORT = ROOT / "reports" / "bank_marketing_50k_v1"


def main():
    train = pd.read_csv(DATA / "train.csv")
    validation = pd.read_csv(DATA / "validation.csv")
    test = pd.read_csv(DATA / "test.csv")
    features = test.drop(columns="y").columns.tolist()
    development = pd.concat([train, validation], ignore_index=True)
    known = pd.MultiIndex.from_frame(development[features].drop_duplicates())
    novel = ~pd.MultiIndex.from_frame(test[features]).isin(known)
    majority = accuracy_score(test.y, np.repeat(train.y.mode().iloc[0], len(test)))

    with (REPORT / "results.csv").open(newline="") as source:
        results = list(csv.DictReader(source))
    holdout = []
    for row in results:
        prediction_file = REPORT / row["policy"] / f"seed{row['seed']}" / "test_predictions.npy"
        subset_accuracy = subset_balanced = ""
        if row["scoring"] == "completed":
            prediction = np.load(prediction_file, allow_pickle=False)
            subset_accuracy = f"{accuracy_score(test.y[novel], prediction[novel]):.2%}"
            subset_balanced = f"{balanced_accuracy_score(test.y[novel], prediction[novel]):.2%}"
        holdout.append((row, subset_accuracy, subset_balanced))

    lines = [
        "# Bank Marketing at 50,000 tokens", "",
        "The experiment uses UCI’s `bank-additional-full.csv` and excludes call duration for a "
        "pre-call prediction task. The stratified split uses seed 42. The agent runs use seeds 101 "
        "and 102. The agent selects a program by completed validation accuracy. The held-out "
        "evaluator receives the selected program and feature-only test queries.", "",
        f"The split has {len(train):,} training, {len(validation):,} validation, and {len(test):,} "
        f"test rows. Test prevalence is {test.y.eq('yes').mean():.2%}. The training-majority "
        f"classifier reaches {majority:.2%} test accuracy and 50.00% balanced accuracy.", "",
        f"Exact feature patterns from training or validation recur in {(~novel).sum():,} test "
        f"rows after excluding duration. The last two columns show a post hoc sensitivity check "
        f"on the {novel.sum():,} remaining rows using the same predictions.", "",
        "| Policy | Seed | Status | Tokens | Completed / started | Test accuracy | Balanced accuracy | "
        "Accuracy on unseen patterns | Balanced accuracy on unseen patterns |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row, subset_accuracy, subset_balanced in holdout:
        accuracy = f"{float(row['accuracy']):.2%}" if row["accuracy"] else "—"
        balanced = f"{float(row['balanced_accuracy']):.2%}" if row["balanced_accuracy"] else "—"
        lines.append(f"| {row['policy']} | {row['seed']} | {row['scoring']} | {int(row['tokens_used']):,} | "
                     f"{row['completed_iterations']}/{row['attempted_iterations']} | {accuracy} | "
                     f"{balanced} | {subset_accuracy or '—'} | {subset_balanced or '—'} |")

    lines.extend(["", f"The table contains {len(results)} of eight planned runs and accounts for "
                  f"{sum(int(row['tokens_used']) for row in results):,} tokens. Comparisons are descriptive "
                  "with two agent seeds on one fixed data split.", "",
                  "[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)"])
    (REPORT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
