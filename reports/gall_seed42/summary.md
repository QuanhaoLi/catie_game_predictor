# Gall seed 42 training results

The pooled Gall AR3 model was trained in four rating-weight modes. Training used all eligible rows in the canonical pre-November G source; validation was the October 2025 holdout. No 2026 test bins were used.

| Model | Weight rule | Active train views | ESS | Batch | Best epoch | October Log Loss | October Accuracy | V100 UUID |
|---|---|---:|---:|---:|---:|---:|---:|---|
| GallU | uniform | 3,144,015 | 3,144,015 | 16,384 | 20 | 0.740537421 | 0.636176 | `GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6` |
| GallL | linear | 3,144,015 | 2,591,607 | 16,384 | 20 | 0.738197498 | 0.637163 | `GPU-bed5ea67-3159-105e-446d-28dcb1991ede` |
| GallE | exp | 3,144,015 | 1,530,052 | 16,384 | 20 | 0.754565361 | 0.630191 | `GPU-57b7239d-a933-1516-848e-7026465e3c47` |
| GallC | cut2300 | 845,848 | 845,848 | 16,384 | 20 | 0.816597543 | 0.591519 | `GPU-f149884f-4989-3f56-23e2-8932c7d466a8` |

The pack has 3,144,015 training views and 311,077 validation views, including the available 3000+ training slice. Each prediction file in the run directory contains 311,077 October validation rows.

Batch probing tried 32,768 first; it OOMed on every V100. 16,384 passed on all four cards and was used for all four modes, with 192 steps per epoch. The C mode used only its 845,848 eligible training views and retained all 311,077 validation views.

Artifacts are under `runs/gall_seed42/<MODEL_ID>/`; logs are under `logs/gall_seed42/`. The full result bundle is `runs/gall_seed42/gall_seed42_full_results.tar.gz`.
