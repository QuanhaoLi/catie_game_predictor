# 2025 TT post-training validation

This report reuses the four saved seed-42 model predictions and evaluates them
with the manual's CPU analysis tool. No Transformer was retrained, and no 2026
TT data was loaded.

## Inputs and checks

- Training pack: `datasets/blitz_wdl_v2/development/train/train.bin`,
  5,078,912 views, SHA-256
  `45d270ad638b4e8b6118202229025f23da59569f0fe32db43630bd55c7a72ec4`.
- Validation pack: `datasets/blitz_wdl_v2/development/validation_titled_tuesday/valid.bin`,
  8,993 views, SHA-256
  `d385a2b4b308894bf80a6ee475e19eaf67be8006e508aa784f839a36801b763c`.
- Both hashes match the catadragon-to-A transfer manifest. The source data
  quality report is `reports/quality-v2.json` (`PASS`); it records zero overlap
  between development training and validation target game IDs.
- All four `views.parquet` files were reused. The analysis checked each
  `(g, side)` key, label, time, event ID, probability row, and one-to-one
  alignment with the validation pack.
- An independent read-only SQLite audit matched all 8,993 validation views to
  their target game, owner side, event ID, and `lagged_both_v1` rating-source
  rows. Both rating sources ended before target start, and both packed ratings
  matched the source row. All 134,895 historical references (15 per view) were
  found for the same player, ended before target start, excluded the target
  game, and contained no duplicate IDs.
- Training uses `mixed_rating_proxy_v1`; validation uses
  `lagged_both_v1`. The packer rejects any accepted validation row whose
  own-player or opponent rating source ends at or after the target start.
  The target result token is zero-masked.
- The 2025 event universe is not an independent complete-event roster, so
  `coverage.csv` leaves total event coverage and zero-view counts blank.

The analysis was run with:

```bash
python post_eval_tools/tt_post_eval.py --train datasets/blitz_wdl_v2/development/train/train.bin --valid datasets/blitz_wdl_v2/development/validation_titled_tuesday/valid.bin --out reports/post_eval_2025_seed42_v1 --views uniform=runs/full_v2_seed42/uniform/validation_scores/views.parquet linear=runs/full_v2_seed42/linear/validation_scores/views.parquet exp=runs/full_v2_seed42/exp/validation_scores/views.parquet cut2300=runs/full_v2_seed42/cut2300/validation_scores/views.parquet
```

The tool's synthetic self-test passed. The actual run completed and wrote
`COMPLETE`. SciPy 1.18.1 was installed in A's existing `predictor` environment
from the project's Tsinghua PyPI mirror so the CPU-only baseline fitter could
run; the model environment/data were otherwise unchanged.

## Same-sample results

All rows below use the same 7,724 games and 8,993 views. Log loss and Brier
are lower-is-better; accuracy and macro F1 are higher-is-better. Hard Elo
baselines do not produce WDL probabilities, so their log loss and Brier are
not applicable.

| Model | Log loss | Brier | Accuracy | Macro F1 | Draw recall | Score MSE |
|---|---:|---:|---:|---:|---:|---:|
| Higher-rated side | — | — | 0.680218 | 0.476133 | 0.000000 | — |
| Classic Elo 400 | — | — | — | — | — | 0.171108 |
| B1: diff only | 0.829259 | 0.468528 | 0.680218 | 0.476101 | 0.000000 | 0.166851 |
| B2: current metadata | 0.802260 | 0.464055 | 0.680218 | 0.476101 | 0.000000 | 0.167047 |
| Uniform | 0.795633 | 0.461249 | 0.681447 | 0.476966 | 0.000000 | 0.166087 |
| Linear | **0.794835** | **0.460803** | 0.681059 | 0.476702 | 0.000000 | **0.165831** |
| Exponential | 0.796995 | 0.461807 | 0.681253 | 0.476831 | 0.000000 | 0.166271 |
| Cut 2300 | 0.798277 | 0.462934 | 0.679764 | 0.475778 | 0.000000 | 0.166843 |

The linear-versus-uniform log-loss difference is `-0.000798`; the event
bootstrap 95% interval is `[-0.002842, 0.001038]` across 18 events, so it
crosses zero. Linear is better than B1 by `-0.034424`
(`[-0.043897, -0.024258]`) and B2 by `-0.007425`
(`[-0.012821, -0.003504]`) on this validation set.

Observed draw rate is 9.658%. None of the four Transformers chooses draw as
its hard argmax on these samples, so their draw recall is zero; this does not
mean their predicted draw probabilities are zero. Linear's mean predicted
draw probability is 9.355%.

## Limits

- This is one seed and the same validation set was used for checkpoint
  selection. Treat paired-event intervals as exploratory; shared players and
  overlapping windows reduce independence.
- B3, the paired no-history Transformer, has not been trained. These results
  do not establish that the 15-game history adds value.
- Without an independent complete 2025 event universe, full event coverage
  cannot be reported. The 7,724 games are scored games, not a certified
  all-event denominator.
- No 2026 TT scores or tuning were performed.
