# 500–1000 rating-band Transformer experiment

This experiment trains one small N15U model using only target samples whose
focal player's pre-target rating proxy is in `[500, 1000)`. The sample unit is
one player-view `(game_id, player_id, side)`, not one account. The same account
may appear in multiple rating bands as its rating changes over time.

## Data and split

The input is the existing full development `train.bin`; the packer makes no API
requests. It uses targets before 1 October 2025 for training and October 2025
targets for temporal validation. The package keeps the original 15-game
history, single-player perspective, masked target result and
`mixed_rating_proxy_v1` ratings.

The current pack has 1,270,704 views in this band across 2,149 players. The
chosen split has 1,182,272 training views and 88,432 validation views. The
train and validation target game IDs are checked for overlap. This October
holdout is an internal development check, not the 2025 TT or 2026 test set.

## Model and training

N15U has 40,003 parameters: width 32, three causal Transformer layers, four
heads, FFN width 128, dropout 0.1, and 15 completed games of history. It uses
the existing AR3 tokens `[diff, mean, result]` for history and `[diff, mean]`
for the target. Training uses equal view weights within the band, seed 42,
batch size 512, AdamW at 0.0003, and up to 10 epochs. Best epoch is selected by
game-equal validation Log Loss with patience 3 epochs.

This model keeps the established small-family parameter scale because the
bucket has fewer accounts than its view count suggests and adjacent stride-1
windows overlap heavily. It does not attempt to estimate a seven-band-balanced
model yet; it isolates performance on this one rating range.

Run the packer and training entry point on the approved host:

```bash
python -m data_processing.rating_band \
  datasets/blitz_wdl_v2/development/train/train.bin \
  --out datasets/experiments/rating_band_500_1000_seed42
python -m train.rating_band_ar3 \
  --config configs/experiments/rating_band_500_1000_seed42.json \
  --device cuda:0
```

The convenience runner selects one idle V100 from the machine-local UUID
allowlist: `scripts/run_rating_band_500_1000.sh`. Outputs are written under
`runs/rating_band_500_1000_seed42/N15U/`.
