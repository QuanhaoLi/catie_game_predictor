# Gall 2026 cross-band inference

11 Gall checkpoints were each evaluated on all six 2026 casual Blitz rating-band test buckets.
All 66 pairs use the manifest's complete 150,000-view denominator and game-equal metrics.
This is an exploratory comparison on the same 2026 snapshot previously used by the G-series matrix.
Gall1U–Gall4U use the original pre-November checkpoints in `runs/gall_history_seed42/`. The temporary copies trained on the 2026 bucket data, along with their configs, runner, and training report, were deleted; none of the scores below comes from those copies.

## Log Loss

| Model | 0-500 | 500-1000 | 1000-1500 | 1500-2000 | 2000-2500 | 2500-3000 |
|---|---:|---:|---:|---:|---:|---:|
| GallU | 0.639442 | 0.651553 | 0.689838 | 0.751018 | 0.811466 | 0.820694 |
| Gall1U | 0.640362 | 0.651825 | 0.688908 | 0.748523 | 0.803847 | 0.796833 |
| Gall2U | 0.641036 | 0.652579 | 0.689872 | 0.749944 | 0.806486 | 0.802339 |
| Gall3U | 0.639360 | 0.651776 | 0.688423 | 0.749162 | 0.804747 | 0.803409 |
| Gall4U | 0.640681 | 0.652177 | 0.689857 | 0.751259 | 0.809622 | 0.811829 |
| Gall10U | 0.640003 | 0.652354 | 0.690254 | 0.753053 | 0.813827 | 0.820857 |
| Gall5U | 0.639692 | 0.652114 | 0.689396 | 0.750618 | 0.809480 | 0.815020 |
| Gall0U | 0.647585 | 0.660856 | 0.702218 | 0.763759 | 0.840952 | 0.886463 |
| GallL | 0.643766 | 0.656332 | 0.693683 | 0.754463 | 0.810092 | 0.810582 |
| GallE | 0.658056 | 0.669568 | 0.706152 | 0.766294 | 0.821129 | 0.830461 |
| GallC | 0.803387 | 0.826789 | 0.858740 | 0.840509 | 0.810150 | 0.790741 |

Full Brier, Accuracy, Macro F1, Draw Recall, games, views, hashes, and GPU UUIDs are in `summary.csv`.

All 66 pairs completed and passed hash and denominator checks.
