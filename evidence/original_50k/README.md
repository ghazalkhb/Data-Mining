# Final report evidence for the 50,000-token comparison

Run this command from the extracted package with Python 3.9 or later.

```sh
python3 regenerate.py
```

The script regenerates `main_results_50k.md` and `runs_50k.csv` offline using only the Python standard library. The CSV has one row for each of the 12 runs. Accuracy is stored as a fraction in the CSV and displayed as a percentage in the table. Housing uses RMSE.

`sources/` contains the saved held-out scoring results and the matching evaluation plans, plus the common budget configuration and the policy amendments. The script verifies each evaluation plan against the hash in its scoring result. Capped AIDE uses the original test evaluation. The other methods use their named 50k evaluations.

`runs/` contains the available raw evidence for capped AIDE and three-state feedback. It includes attempt logs, token ledgers, journals, run summaries, and selected programs. The B5 and full gated runs are documented by their saved scoring records, which include attempt counts and token spend. Their raw ledgers and attempt logs were unavailable in the workspace. Each CSV row identifies the evidence used for that run.

This package reproduces the table from saved scoring records. Every policy uses one run per dataset with seed 42.
