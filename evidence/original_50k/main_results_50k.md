# Main results at 50,000 tokens

Each cell gives the held-out score and completed attempts out of attempts started. One run per policy and dataset, seed 42.

| Policy | California Housing RMSE ↓ | German Credit accuracy ↑ | KC1 accuracy ↑ |
| --- | ---: | ---: | ---: |
| Capped AIDE (B1) | 0.4164 · 7/8 | 72.00% · 6/7 | 86.26% · 7/8 |
| Original feedback heuristic (B5) | 0.4255 · 3/10 | 75.50% · 3/10 | 85.55% · 3/10 |
| Three-state feedback only | 0.4392 · 3/10 | 70.50% · 4/10 | 87.20% · 3/10 |
| Full gated allocator | 0.4015 · 6/10 | 74.50% · 7/10 | 85.55% · 6/10 |
