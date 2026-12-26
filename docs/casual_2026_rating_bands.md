# 2026 casual Blitz rating band collection

This pipeline builds two exact size datasets from 2026 rated Standard Blitz games:
focal rating 500–999 and 1000–1499, with 150,000 valid player views per band.

## Collection design

The planner reads the existing 2025 `final_train` pack and `indexes/games.sqlite`.
It estimates useful 2026 account-months from valid 2025 15-game windows, then
selects only a sparse set of account-month requests. It does not request all
months for every account. The current queue uses a 1.5 forecast multiplier and
seed 42; the final packer checks real 2026 windows and selects exactly 150,000
views in each band.

Only the requested monthly archive URL is called. The collector does not first
request `/archives` for each account. Requests remain serial, use a persistent
HTTP session and gzip, and apply `Retry-After` on HTTP 429. HTTP 404 is recorded
as a terminal empty month. Existing 2025 data supplies historical context; no
new 2025 archive is requested.

Targets must be rated Standard Blitz with a resolved result and no tournament
marker. Every 2026 Titled Tuesday game ID in `indexes/tt2026_v1.sqlite` is
excluded. Unknown or unavailable 2026 months are recorded as history gaps, so a
window cannot silently cross an uncollected month. The pack uses the
`mixed_rating_proxy_v1` rating policy: the focal player's most recent rating
before the target and the opponent's rating reported after the target.

## Commands

Run from the project root in the `predictor` environment:

```bash
python -m data_processing.plan_casual_rating_band_queue \
  indexes/games.sqlite datasets/blitz_wdl_v2/final_train/train.bin \
  --out raw/validation_2026_casual_bands \
  --target-views 150000 --forecast-multiplier 1.5 \
  --max-months-per-player 3 --seed 42

python -m data_processing.collect \
  raw/validation_2026_casual_bands/roster.csv \
  raw/validation_2026_casual_bands \
  --lo 2025-01 --hi 2027-01 --years 2026 \
  --limit 2201 --direct-months

python -m data_processing.build_casual_rating_band_dataset \
  --base-db indexes/games.sqlite \
  --raw-root raw/validation_2026_casual_bands \
  --roster raw/validation_2026_casual_bands/roster.csv \
  --tt-db indexes/tt2026_v1.sqlite \
  --work-db indexes/casual_2026_bands_seed42.sqlite \
  --out datasets/experiments/casual_2026_rating_bands_seed42 \
  --end-date 2026-12-26 --target-views 150000 --seed 42
```

The planner writes `plan.json`, `roster.csv`, and an account-month audit CSV.
The builder writes candidate windows, exact size `train.bin` files under
`buckets/500_1000/` and `buckets/1000_1500/`, plus an aggregate manifest and
summary. Raw archives, account lists, SQLite copies, and binary packs stay out
of Git.

If a completed first pass yields fewer than 150,000 valid views in either
bucket, make a supplemental plan in a new directory and exclude the account
months already requested. Set each plan's `--bands` and forecast target from
the measured shortage; a 1.5 multiplier is only a queue estimate:

```bash
python -m data_processing.plan_casual_rating_band_queue \
  indexes/games.sqlite datasets/blitz_wdl_v2/final_train/train.bin \
  --out raw/validation_2026_casual_bands_supplement_low \
  --bands 500-1000 --target-views 110000 --forecast-multiplier 1.5 \
  --max-months-per-player 3 --seed 43 \
  --exclude-roster raw/validation_2026_casual_bands/roster.csv

python -m data_processing.plan_casual_rating_band_queue \
  indexes/games.sqlite datasets/blitz_wdl_v2/final_train/train.bin \
  --out raw/validation_2026_casual_bands_supplement_mid \
  --bands 1000-1500 --target-views 40000 --forecast-multiplier 1.5 \
  --max-months-per-player 3 --seed 43 \
  --exclude-roster raw/validation_2026_casual_bands/roster.csv

python -m data_processing.collect \
  raw/validation_2026_casual_bands_supplement_low/roster.csv \
  raw/validation_2026_casual_bands \
  --lo 2025-01 --hi 2027-01 --years 2026 \
  --limit 2201 --direct-months

python -m data_processing.collect \
  raw/validation_2026_casual_bands_supplement_mid/roster.csv \
  raw/validation_2026_casual_bands \
  --lo 2025-01 --hi 2027-01 --years 2026 \
  --limit 2201 --direct-months

python -m data_processing.build_casual_rating_band_dataset \
  --base-db indexes/games.sqlite \
  --raw-root raw/validation_2026_casual_bands \
  --roster raw/validation_2026_casual_bands/roster.csv \
  --extra-roster raw/validation_2026_casual_bands_supplement_low/roster.csv \
  --extra-roster raw/validation_2026_casual_bands_supplement_mid/roster.csv \
  --tt-db indexes/tt2026_v1.sqlite \
  --work-db indexes/casual_2026_bands_seed42.sqlite --reuse-work-db \
  --out datasets/experiments/casual_2026_rating_bands_seed42_v2 \
  --end-date 2026-12-26 --target-views 150000 --seed 42
```
