# Gall 2026 cross-band inference

7 Gall checkpoints were each evaluated on all six 2026 casual Blitz rating-band test buckets.
All 42 pairs use the manifest's complete 150,000-view denominator and game-equal metrics.
This is an exploratory comparison on the same 2026 snapshot previously used by the G-series matrix.

## Log Loss

| Model | 0-500 | 500-1000 | 1000-1500 | 1500-2000 | 2000-2500 | 2500-3000 |
|---|---:|---:|---:|---:|---:|---:|
| GallU | 0.639442 | 0.651553 | 0.689838 | 0.751018 | 0.811466 | 0.820694 |
| Gall10U | 0.640003 | 0.652354 | 0.690254 | 0.753053 | 0.813827 | 0.820857 |
| Gall5U | 0.639692 | 0.652114 | 0.689396 | 0.750618 | 0.809480 | 0.815020 |
| Gall0U | 0.647585 | 0.660856 | 0.702218 | 0.763759 | 0.840952 | 0.886463 |
| GallL | 0.643766 | 0.656332 | 0.693683 | 0.754463 | 0.810092 | 0.810582 |
| GallE | 0.658056 | 0.669568 | 0.706152 | 0.766294 | 0.821129 | 0.830461 |
| GallC | 0.803387 | 0.826789 | 0.858740 | 0.840509 | 0.810150 | 0.790741 |

Full Brier, Accuracy, Macro F1, Draw Recall, games, views, hashes, and GPU UUIDs are in `summary.csv`.

All 42 pairs completed and passed hash and denominator checks.
