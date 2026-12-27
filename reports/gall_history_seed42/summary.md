# Gall history-length ablation — seed 42

All models use uniform U weighting and the same all-rating train/October-validation pack. GallU (15 games) is the existing reference. Gall0U through Gall10U were trained from scratch; only history length changed.

| Model | History games | Sequence length | Parameters | Train views | Best epoch | October Log Loss | October Accuracy | Δ Log Loss vs GallU (15) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gall0U | 0 | 2 | 102,443 | 3,144,015 | 18 | 0.773511460 | 0.613597 | +0.032974039 |
| Gall1U | 1 | 5 | 102,443 | 3,144,015 | 20 | 0.731484322 | 0.640871 | -0.009053099 |
| Gall2U | 2 | 8 | 102,443 | 3,144,015 | 18 | 0.734847619 | 0.639878 | -0.005689803 |
| Gall3U | 3 | 11 | 102,443 | 3,144,015 | 20 | 0.734296469 | 0.639038 | -0.006240952 |
| Gall4U | 4 | 14 | 102,443 | 3,144,015 | 20 | 0.737403800 | 0.638263 | -0.003133622 |
| Gall5U | 5 | 17 | 102,443 | 3,144,015 | 20 | 0.738635169 | 0.637189 | -0.001902252 |
| Gall10U | 10 | 32 | 102,443 | 3,144,015 | 20 | 0.741922581 | 0.634570 | +0.001385160 |
| GallU | 15 | 47 | 102,443 | 3,144,015 | 20 | 0.740537421 | 0.636176 | +0.000000000 |

The 47-position table is fixed; shorter sequences use its trailing `3H+2` positions. Thus every model has 102,443 parameters. Gall0U sees only current Diff/Mean and no historical result tokens.

All runs use seed 42, batch 16,384, 20 epochs maximum, patience 4, AdamW (`lr=0.0003`, `weight_decay=0.01`), and the same 2025-10 validation split. No 2026 data were used for these original history-length checkpoints. Gall0U–Gall5U, Gall10U, and Gall1U–Gall4U have since been evaluated on all six 2026 rating-band buckets. The Gall1U–Gall4U scores use these original pre-November checkpoints.

Checkpoints and October predictions are under `runs/gall_history_seed42/<MODEL_ID>/` for Gall0U–Gall10U and `runs/gall_seed42/GallU/` for the 15-game reference.
