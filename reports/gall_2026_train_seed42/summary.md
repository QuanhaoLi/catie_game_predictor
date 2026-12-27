# Gall 2026-bucket training — Gall1U–Gall4U, seed 42

Gall1U–Gall4U were trained on the six 2026 150,000-view rating buckets concatenated into one 900,000-view pool. The original 2026 test sample was explicitly reclassified as training data for these four models. There is no 3000+ bucket.

| Model | History | Sequence | Parameters | Train views | Validation views | Best epoch | October Log Loss | October Accuracy | V100 UUID |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Gall1U | 1 | 5 | 102,443 | 900,000 | 311,077 | 20 | 0.772643183 | 61.403187% | `GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6` |
| Gall2U | 2 | 8 | 102,443 | 900,000 | 311,077 | 20 | 0.773018615 | 61.465314% | `GPU-bed5ea67-3159-105e-446d-28dcb1991ede` |
| Gall3U | 3 | 11 | 102,443 | 900,000 | 311,077 | 9 | 0.776751663 | 61.252869% | `GPU-57b7239d-a933-1516-848e-7026465e3c47` |
| Gall4U | 4 | 14 | 102,443 | 900,000 | 311,077 | 20 | 0.773404333 | 61.449413% | `GPU-f149884f-4989-3f56-23e2-8932c7d466a8` |

All four runs used uniform U weights, seed 42, the same 102,443-parameter architecture, batch 16,384, 20 epochs maximum, and patience 4. October 2025 was used for validation; it predates the 2026 training pool, so these scores are retrospective validation readings.

No 2026 held-out test was run for these models because the six 2026 buckets are their training data. The previous 2026 cross-band test scores remain only for models that were trained without these bins.

Checkpoint, history, and October prediction files are under `runs/gall_2026_train_seed42/<MODEL_ID>/`; logs are under `logs/gall_2026_train_seed42/`. The full output archive is `runs/gall_2026_train_seed42/gall_2026_train_full_results.tar.gz`.
