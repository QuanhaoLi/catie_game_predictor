# G rating-band models

The G series contains one 15-history W/D/L model per focal-player rating
bracket. The pre-existing N15U checkpoint is registered as `G500-1000`; its
original checkpoint path and legacy ID remain available.

## Data boundary and sizing

Training targets are rated, non-tournament Standard Blitz player views whose
target game finished before 2025-11-01 UTC. October 2025 is the internal
validation holdout, and every target on or after the hard cutoff is excluded
from training and validation. The 2026 bracket packs are test sets only.

Use the existing G500-1000 scale, 40,003 parameters for 1,182,272 training
views, as a reference of about 30 views per parameter. New G models scale to
the available training views at that ratio:

| Model | Training views | October validation views | Parameters | Train views / parameter |
|---|---:|---:|---:|---:|
| G0-500 | 156,386 | 10,501 | 4,227 | 37.0 |
| G500-1000 | 1,182,272 | 88,432 | 40,003 | 29.6 |
| G1000-1500 | 803,275 | 76,692 | 23,139 | 34.7 |
| G1500-2000 | 503,987 | 55,082 | 15,867 | 31.8 |
| G2000-2500 | 516,889 | 47,447 | 15,867 | 32.6 |
| G2500-3000 | 523,055 | 65,155 | 15,867 | 33.0 |

The G500-1000 values describe the existing legacy checkpoint. Its earlier
development pack predates the casual-only target filter used for the new G
training packs.

## Architecture and training

All new G models keep the AR3 causal format: `[diff, mean, result]` for each of
15 prior player-view games, followed by target `[diff, mean]`; the current
result is predicted. Rating inputs use `mixed_rating_proxy_v1`. Training uses
uniform view weights, seed 42, AdamW, batch size 512, learning rate 0.0003,
weight decay 0.01, 10 epochs maximum, and patience 3 on game-equal October
validation Log Loss.

Each model has a separate file in
`configs/experiments/g_<low>_<high>_seed42.json`; run it with:

```bash
python -m train.rating_band_ar3 \
  --config configs/experiments/g_0_500_seed42.json \
  --device cuda:0
```

The machine runner must expose one approved V100 UUID to each process and map
it to `cuda:0`. The GTX 750 is excluded. Outputs go under
`runs/g_series_seed42/G<low>-<high>/`.

The model registry maps `G500-1000` to the existing
`runs/rating_band_500_1000_seed42/N15U/model.pt` checkpoint and records every
new checkpoint separately. Any added training account-months must target 2025
months before November; no new 2024 archive request is permitted.

The completed seed 42 runs and their October validation scores are in
[`reports/g_series_seed42/summary.md`](../reports/g_series_seed42/summary.md).

The six G checkpoints are each evaluated on all six 2026 casual rating-band
test buckets by `python scripts/evaluate_g_series_2026_round_robin.py`. The
script assigns the 36 pairs round-robin across four V100 UUIDs and saves each
prediction and metric under `runs/g_series_2026_test_seed42/results/`. The
summary and full metrics are in
[`reports/g_series_2026_test_seed42/summary.md`](../reports/g_series_2026_test_seed42/summary.md)
and `summary.csv`.
