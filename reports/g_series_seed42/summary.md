# G rating-band training summary — seed 42

Five new models completed training. The existing `N15U` checkpoint is retained
as `G500-1000` and was not retrained. The 3000+ bracket remains out of scope.

## Data boundary

New G targets are rated, non-tournament Standard Blitz player views dated
before `2025-11-01 00:00 UTC`. October 2025 (`2025-10-01` through the exclusive
`2025-11-01` boundary) is the validation holdout. Training used the existing
`mixed_rating_proxy_v1` rating inputs. No 2026 test data was read, and no API
requests or new 2024 downloads were made for this run.

## Models

| Model | Train views | October validation views | Parameters | Train views / parameter | Best epoch | Best validation Log Loss |
|---|---:|---:|---:|---:|---:|---:|
| G0-500 | 156,386 | 10,501 | 4,227 | 36.99 | 10 | 0.660604780 |
| G500-1000 | 1,182,272 | 88,432 | 40,003 | 29.55 | Existing | — |
| G1000-1500 | 803,275 | 76,692 | 23,139 | 34.72 | 10 | 0.712442830 |
| G1500-2000 | 503,987 | 55,082 | 15,867 | 31.77 | 10 | 0.774195867 |
| G2000-2500 | 516,889 | 47,447 | 15,867 | 32.58 | 9 | 0.831059541 |
| G2500-3000 | 523,055 | 65,155 | 15,867 | 32.96 | 10 | 0.875384544 |

All newly trained brackets met or exceeded the approximately 30 training-view
per-parameter sizing target. The legacy `G500-1000` pack predates the
casual-only target filter, so its training data are not identical to the new
packs.

## V100 assignment

Each process saw one approved V100 UUID as `cuda:0`; the GTX 750 was not used.

| Model | V100 UUID |
|---|---|
| G0-500 | `GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6` |
| G1000-1500 | `GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6` |
| G1500-2000 | `GPU-bed5ea67-3159-105e-446d-28dcb1991ede` |
| G2000-2500 | `GPU-57b7239d-a933-1516-848e-7026465e3c47` |
| G2500-3000 | `GPU-f149884f-4989-3f56-23e2-8932c7d466a8` |

All runs finished, their checkpoints and validation predictions are present,
and the training processes have exited. Results and artifacts are on host A at
`~/game_predictor/runs/g_series_seed42/<MODEL_ID>/`; logs are under
`~/game_predictor/logs/train_<MODEL_ID>_seed42.log`. The reused G500-1000
checkpoint remains at `~/game_predictor/runs/rating_band_500_1000_seed42/N15U/model.pt`.

## Reproduction

From `~/game_predictor`, activate `predictor`, then expose the assigned V100
UUID to the selected configuration:

```bash
source ~/game_predictor/miniconda3/etc/profile.d/conda.sh
conda activate predictor
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6 \
python -u -m train.rating_band_ar3 \
  --config configs/experiments/g_1000_1500_seed42.json --device cuda:0
```

Use the matching config and UUID from the table for each model. Training
outputs include `model.pt`, `meta.json`, `training_complete.json`,
`history.csv`, and `validation_predictions.csv`.
