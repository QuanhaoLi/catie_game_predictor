# Existing 40k pilot models on the full 2025 TT validation set

The four existing seed-42 `pilot_40k` checkpoints on A were evaluated on the
same full 2025 TT validation pack used for the 151,811-parameter models. This
was CPU inference only; none of the models was retrained. Each score covers
7,724 games and 8,993 views.

`pilot_40k` has 39,043 parameters (width 32, four heads, three layers,
feed-forward width 128). The full model has 151,811 parameters. The pilot
checkpoints were trained on 820,707 views from the 500-account development
pack; the full checkpoints used 5,078,912 development views. Therefore this
is a comparison of the existing pilot system with the full-cohort system, not
an isolated model-size experiment.

| Weight mode | Pilot Log Loss | Full Log Loss | Pilot − Full | 95% event-bootstrap interval | Pilot accuracy | Full accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 0.813961 | 0.795633 | +0.018327 | [+0.011175, +0.023967] | 68.05% | 68.14% |
| Linear | 0.809975 | 0.794835 | +0.015140 | [+0.009005, +0.020588] | 68.05% | 68.11% |
| Exponential | 0.809056 | 0.796995 | +0.012061 | [+0.007178, +0.015851] | 68.05% | 68.13% |
| Cut 2300 | 0.810981 | 0.798277 | +0.012704 | [+0.010588, +0.016028] | **68.11%** | 67.98% |

Positive differences mean the pilot has higher (worse) Log Loss. The event
bootstrap resampled the same 18 validation events 10,000 times with seed 42.
The full model has lower Log Loss in all four modes; Cut 2300 is an exception
on hard accuracy, where the pilot is slightly higher. Linear's paired result
is +0.015140 Log Loss for the pilot, with a 95% event interval wholly above
zero.

The pilot checkpoint selection used its original 127-game, 187-view validation
pack. That pack shares 19 games and 31 views with the full validation set, so
the pilot result is not fully untouched. The full models also selected their
checkpoints on the full validation set. Treat both results as development
validation, not independent test performance. The 2026 TT test data was not
used.

The `pilot40k_*` prediction outputs were generated under
`runs/pilot500_40k_seed42/*/validation_scores_full_2025_tt/` on A. The detailed
metrics, including Brier score and fused Log Loss, are in `metrics.csv`.
