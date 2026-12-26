# G-series 2026 rating-band test

Six G checkpoints were evaluated on each of the six 2026 casual Blitz test buckets.
The 36 pairs use the manifest's full 150,000-view denominator per bucket and game-equal metrics.

## Log Loss

| Model | 0-500 | 500-1000 | 1000-1500 | 1500-2000 | 2000-2500 | 2500-3000 |
|---|---:|---:|---:|---:|---:|---:|
| G0-500 | 0.671469 | 0.721945 | 0.854324 | 0.910918 | 0.976384 | 1.007091 |
| G500-1000 | 0.651160 | 0.658895 | 0.731047 | 1.140832 | 1.550236 | 1.605161 |
| G1000-1500 | 0.887968 | 0.756696 | 0.697637 | 0.794198 | 1.081490 | 1.155979 |
| G1500-2000 | 0.986683 | 0.974526 | 0.752198 | 0.762141 | 0.872870 | 0.964987 |
| G2000-2500 | 1.039551 | 1.076195 | 1.001617 | 0.846985 | 0.839145 | 0.941553 |
| G2500-3000 | 1.115078 | 1.164421 | 1.145913 | 1.113307 | 0.896662 | 0.878132 |

Full Log Loss, Brier, Accuracy, Macro F1, Draw Recall, game counts, hashes and GPU UUIDs are in `summary.csv`.

All 36 model × bucket evaluations completed and passed hash and denominator checks.
