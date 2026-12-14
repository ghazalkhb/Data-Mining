# Amendment: SELA under the shared token budget — v2 (bug fix)

Date written: November 1, 2026, after the v1 runs and before any v2 run. Supersedes `protocols/amendment_sela_v1/` for new runs. Everything in v1 applies unchanged except the one fix below. The v1 files and the v1 run folder (`runs/sela_v1`) are kept as they are and reported.

## What went wrong in v1

The v1 run (November 1, 2026, about 19:46–19:53) produced:

| Dataset | v1 status | Finished simulations | Tokens |
| --- | --- | :---: | ---: |
| California Housing | error: `AttributeError: 'ThinkingBlock' object has no attribute 'text'` | 0 | 4,956 |
| Credit G | budget exhausted | 1 | 46,798 |
| KC1 | budget exhausted | 1 | 50,000 |

Claude Sonnet 5.5 can return a thinking block before the text block. The pinned MetaGPT reads `response.content[0].text`, which fails on a thinking block. The AIDE backend used by every other baseline reads only text blocks, so it never had this problem. The fault was in this project's adapter (`sela_baseline/capped_llm.py`), which passed the raw reply to MetaGPT unchanged. It is a harness bug, not part of SELA's method.

In Housing the failure hit the first call (insight generation, outside SELA's retry loop) and ended the run. In Credit G and KC1 the same exception can occur inside a simulation, where SELA catches it and retries the simulation, spending tokens without a result. A v1 cell is therefore not a valid measurement of SELA under the budget whether or not it crashed.

## The fix

`capped_llm.py` now replaces MetaGPT's `get_choice_text` with a function that joins the text of all text blocks and ignores thinking blocks — the same rule as `baselines/common/backend.py`. Token accounting is unchanged: thinking tokens are output tokens and are charged as before. The offline self-test's fake model now puts a thinking block first in every reply, so this case is tested.

## Re-run rule

All three datasets are re-run under v2 into `runs/sela_v2` (not only Housing), so that every SELA cell uses the same code. This is a whole-run restart after a harness fix, which `midterm_v1` allows only through a named amendment written before the restart: this document. v1 costs (101,754 tokens) are reported as failed recovery costs; v1 results are not pooled with v2 and are not used to choose anything. No other setting changes: model, 50,000-token cap, splits, seed 42, 10 rollouts, packages, metrics and test replay are as in v1.

## Commands

```sh
~/sela/venv/bin/python -m sela_baseline.selftest      # offline, now with thinking blocks
~/sela/venv/bin/python -m sela_baseline.run check     # verifies the v2 hashes
caffeinate -i ~/sela/venv/bin/python -m sela_baseline.run run-all --run-root runs/sela_v2
~/sela/venv/bin/python -m sela_baseline.evaluate      # scores runs/sela_v2
```
