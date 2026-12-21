# 500-account 40K pilot result

The pilot ran on A with four Tesla V100 GPUs. It used the isolated 500-account
index copied from catadragon, leaving A's previous 76-player `games.sqlite` and
damaged `.part` file untouched. The transferred index passed gzip and SQLite
integrity checks and contained 500 players, 1,323,069 games, and 1,326,230 owner
rows.

## Model and data

The pilot model has 39,043 parameters: 7-to-32 input projection, three
pre-norm Transformer layers, four heads, FFN width 128, GELU, 0.1 dropout, and
the unchanged 16-by-7 input and three-class output. The formal 151,811-parameter
model remains the default. All four runs used seed 42, batch 512, identical
initialization and normalization, and a maximum of 10 epochs with the existing
effective-pass early stopping.

| Training target year | Samples | Unique target games | Players |
|---|---:|---:|---:|
| 2024 | 423,210 | 422,406 | 459 |
| 2025, development Jan–Oct | 397,497 | 396,940 | 452 |
| 2025, final full year | 464,110 | 463,493 | 454 |

The development pack contains 820,707 samples. Validation contains 187 views
from 127 games, including 60 paired views.

## Validation results

| Weight mode | Best step | Game log loss | Fused game log loss | Game Brier | Fused Brier | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 522 | 0.61734 | 0.61716 | 0.37264 | 0.37254 | 0.71654 |
| Linear | 522 | 0.61017 | 0.60988 | 0.36768 | 0.36744 | 0.71654 |
| Exponential | 522 | 0.60655 | 0.60619 | 0.36449 | 0.36422 | 0.71260 |
| 2300+ only | 522 | 0.62243 | 0.62195 | 0.36900 | 0.36861 | 0.72835 |

All metrics use the same 127 validation games. This is a pipeline and learning
curve check; the small validation set is too limited to establish a reliable
weighting winner. The 2026 Titled Tuesday test was not used.
