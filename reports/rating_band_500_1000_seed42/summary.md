# G500-1000 · legacy N15U checkpoint

## Result

| Model | Parameters | Best epoch | Validation Log Loss ↓ | Validation Accuracy ↑ | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: |
| G500-1000 (legacy N15U) | 40,003 | 8 / 10 | 0.707607 | 63.53% | 15m 28s |

Validation used 88,432 views from 88,235 target games and 1,034 focal accounts. Its W/D/L counts were 42,762 / 2,937 / 42,733. Training used 1,182,272 views from 1,178,205 target games and 2,122 focal accounts; W/D/L counts were 571,418 / 40,316 / 570,538.

## Setup

- Rating bucket: focal-player target rating `[500, 1000)`.
- Split: targets before 2025-10-01 trained the model; October 2025 targets selected the checkpoint. Target game IDs are disjoint.
- Ratings: existing `mixed_rating_proxy_v1` pack; focal player uses a prior rating and opponent uses target-game postgame rating.
- Model ID: `G500-1000`; architecture: AR3 N15U, 15-game history, width 32, 3 layers, 4 heads, FFN 128, dropout 0.1, causal attention.
- Training: uniform view weights, seed 42, batch 512, AdamW, learning rate 0.0003, weight decay 0.01, up to 10 epochs, patience 3.
- Input source: existing full development pack; no API requests were made.

The raw view-to-parameter ratio is 29.6 for this training split. This existing checkpoint is registered as G500-1000; the original N15U run path remains available. It predates the new casual-only G training packs. Rolling windows overlap, so views are not independent observations. This is one seed and an internal temporal validation, not an independent test result. The epoch-by-epoch values are in [`epoch_metrics.csv`](epoch_metrics.csv); the checkpoint remains on A under `runs/rating_band_500_1000_seed42/N15U/`.
