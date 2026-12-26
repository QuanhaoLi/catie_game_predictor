# 2026 casual Blitz rating-band test sets

The target is six exact-size datasets from 2026 rated Standard Blitz games, each
with 150,000 valid player views: `[0, 500)`, `[500, 1000)`, `[1000, 1500)`,
`[1500, 2000)`, `[2000, 2500)`, and `[2500, 3000)`. The `3000+` band is omitted.
The first two buckets are already built. The all-band pass reuses saved monthly
archive caches, including TT-participant histories while excluding TT game IDs
as targets.

## Collection design

The planner reads existing 2025 account-view windows and the indexed 2026
archive cache. It estimates useful account-months, then requests only selected
monthly archives. For `[0, 500)`, it also samples low-rated opponents observed
in cached non-tournament games, since the existing core cohort did not contain
enough low-band candidates. It does not request all months for every account.
The final packer checks real 15-game windows and selects exactly 150,000 views
in each band.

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

For the low-band expansion, the opponent's recorded postgame rating is used
only to discover candidate accounts. Final inclusion in `[0, 500)` is decided
from each target player's own pregame rating proxy during packing.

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
The builder writes candidate windows, exact size `train.bin` files under the
six `buckets/{low}_{high}/` directories, plus an aggregate manifest and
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
