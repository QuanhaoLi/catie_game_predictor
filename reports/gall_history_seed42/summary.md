# Gall history-length ablation — seed 42

GallU (15 games) is the existing pooled baseline. Gall10U, Gall5U, and Gall0U were trained from scratch on the same all-rating G train pack with uniform view weights. Only history length changed.

| Model | History games | Sequence length | Parameters | Train views | October validation views | Best epoch | Best validation Log Loss | Best validation Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GallU | 15 | 47 | 102,443 | 3,144,015 | 311,077 | 20 | 0.740537421 | 0.636176 |
| Gall10U | 10 | 32 | 102,443 | 3,144,015 | 311,077 | 20 | 0.741922581 | 0.634570 |
| Gall5U | 5 | 17 | 102,443 | 3,144,015 | 311,077 | 20 | 0.738635169 | 0.637189 |
| Gall0U | 0 | 2 | 102,443 | 3,144,015 | 311,077 | 18 | 0.773511460 | 0.613597 |

All variants use the same 102,443-parameter width-52, three-layer, four-head AR3 model and fixed 16,384 batch. The 47-position table is retained; shorter sequences use its trailing positions. Gall0U receives only current Diff/Mean and no historical result tokens.

Training/validation targets use the same 2025-11 hard boundary as GallU: train before 2025-10-01, October validation through the exclusive 2025-11-01 boundary. No 2026 test data were read for this ablation.

Checkpoints, histories, and October predictions are under `runs/gall_history_seed42/<MODEL_ID>/`; the full transferred result bundle is `runs/gall_history_seed42/gall_history_seed42_results.tar.gz`.
