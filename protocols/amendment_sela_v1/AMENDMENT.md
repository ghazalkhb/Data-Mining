# Amendment: SELA under the shared token budget — v1

Date written: November 1, 2026. Status: **frozen before any live run of this method.** A named amendment to `protocols/midterm_v1/` adding a second agent architecture. No file fingerprinted by `midterm_v1` is changed.

Source: Yizhou Chi et al., *SELA: Tree-Search Enhanced LLM Agents for Automated Machine Learning*, arXiv:2410.17238 (2024). Official code: MetaGPT, `metagpt/ext/sela`.

## Why

The baseline plan asks whether results extend beyond one agent architecture. SELA is a different agent: an LLM proposes insights for each pipeline stage, Monte Carlo tree search (MCTS) chooses insight combinations, and MetaGPT's Data Interpreter writes and runs the code for each rollout. The best node by dev (validation) score is selected.

## Code version (pinned)

MetaGPT commit `b710365fabc4a150b2a6cb90ca0ec44d01f1e38b` (2024-10-31), the last commit that touches SELA. The newest MetaGPT is not used because its Data Interpreter no longer passes the user requirement (data paths, target, metric) into code-writing prompts in SELA's plan-and-act mode; at the pinned commit it does. SELA's own code is identical in both. Python 3.11 (MetaGPT requires < 3.12), separate environment built by `sela_baseline/setup_sela.sh`. Dependency overrides needed to install today (`sela_baseline/overrides.txt`): lancedb ≥ 0.5 (0.4.0 is no longer published; SELA does not use it), anthropic 0.47.2 (token counting), numpy 1.26.4, typing-extensions 4.15.0, anyio 4.14.2. scikit-learn 1.3.2 as pinned by MetaGPT.

## Controls kept from midterm_v1

Same original Track A splits (train → SELA train, validation → SELA dev; verified by hash), `claude-sonnet-5-5`, 50,000 input + output tokens per run including every SELA call (insight proposal, instruction rewriting, planning, code, reflection, score extraction), at most 4,096 output tokens per call, provider-default sampling, zero SDK retries, seed 42 (Python and NumPy, which drive SELA's random choices), one run per dataset, primary metrics RMSE / accuracy, independent test scoring.

## Documented deviations from the SELA paper

| Item | SELA paper / code default | Here, and why |
| --- | --- | --- |
| Model | DeepSeek-V2.5 | Claude Sonnet 5.5, as all baselines |
| Budget | No token cap | Strict 50,000-token cap: each call is counted before sending, output is limited to what remains, and the search stops when the next call cannot fit (`sela_baseline/capped_llm.py`) |
| Test data | Agent gets unlabeled test features and writes test predictions | Hidden. SELA's "test" files are copies of dev. The selected code is replayed once on the real test features after the run (`sela_baseline/evaluate.py`) |
| Packages | XGBoost, LightGBM, CatBoost installed | Not installed; the task text says to use numpy, pandas, scipy, scikit-learn only, as AIDE was told |
| Selection metric | F1 for Credit-G and KC1 | Accuracy (classification) and RMSE (Housing), the project's primary metrics |
| Insight pool | Prepared offline | Generated from scratch inside the run (SELA's `--from_scratch`), so its cost is inside the cap |
| Rollouts | 10 | 10 requested; the cap will likely stop the search earlier, which is reported |

Everything else is SELA's code and defaults: MCTS with UCT-DP (exploration 1.4, unvisited 0.8), max depth 4, reflection on, role timeout 1,000 s, SELA's prompts and its external dev scoring.

## Stopping, selection and failures

The search ends after 10 rollouts or when the cap stops a call. The selected solution is the finished simulation with the best externally computed dev score (first wins ties); a simulation interrupted by the cap is not eligible. A transport error or accounting violation aborts the cell (no retry). No finished simulation = a failed cell reported as N/A. SELA's own internal retries of a failed simulation are part of its method and stay inside the cap.

## Test scoring

`sela_baseline/evaluate.py` replays the selected node's final per-task code in order in a fresh process with train, dev and the real test features (labels held by the evaluator), with paths rewritten from the run folder to the replay folder and nothing else changed, no network and CSV access limited to that folder. Test predictions are scored with the unchanged `score_predictions` from `scripts/evaluate_original_test_splits.py`. Predeclared label normalisation: KC1 predictions given as 0/1 or "True"/"False" are mapped to booleans. The replayed dev predictions are compared with those SELA scored during the search and the match is reported.

## Commands

```sh
sh sela_baseline/setup_sela.sh                       # once; no cost
~/sela/venv/bin/python -m sela_baseline.selftest      # offline end-to-end test with a fake model; no cost
~/sela/venv/bin/python -m sela_baseline.run check     # hashes, splits, environment; no cost
export ANTHROPIC_API_KEY="<new key>"                  # shell only
caffeinate -i ~/sela/venv/bin/python -m sela_baseline.run run-all --run-root runs/sela_v1
~/sela/venv/bin/python -m sela_baseline.evaluate      # test scoring; no cost
```
