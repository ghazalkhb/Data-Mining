# Token audit: runs/three_state_feedback_50k_v1

Waste = tokens spent in attempts that stopped before producing a scored node (budget aborts), as a share of tokens used. From run logs only; no LLM calls.

| Dataset | Policy | Tokens used / budget | Completed steps | Aborted (with printed score) | Skipped | Waste | Step cost range | Stages | Ledger |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| california_housing | three_state_feedback | 48,908 / 50,000 | 3 | 6 (5) | 1 | 64% | 5,025–6,653 | draft 3 | reconciles |
| credit_g | three_state_feedback | 49,372 / 50,000 | 4 | 6 (3) | 0 | 50% | 5,622–6,771 | draft 4 | reconciles |
| kc1 | three_state_feedback | 50,000 / 50,000 | 3 | 7 (6) | 0 | 61% | 5,690–7,536 | draft 3 | reconciles |
