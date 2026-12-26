# 2026 casual Blitz test sets by rating band

This experiment creates six 2026 casual Blitz test sets, each with exactly
150,000 valid player-view samples:

| Focal pregame rating | Test views |
|---|---:|
| `[0, 500)` | 150,000 |
| `[500, 1000)` | 150,000 |
| `[1000, 1500)` | 150,000 |
| `[1500, 2000)` | 150,000 |
| `[2000, 2500)` | 150,000 |
| `[2500, 3000)` | 150,000 |

The `3000+` bracket is omitted. Targets are rated Standard Blitz games that
finished from 2026-01-01 through 2026-12-25 UTC. All 2026 Titled Tuesday game
IDs and all games with tournament markers are excluded.

## Sampling and rating rules

Each sample is a player-view with 15 valid prior games. Account-month archives
are requested directly and serially; there is no blanket download of all months
for every account. Existing monthly archives from the TT index are reused for
history and casual targets. The observed-opponent roster expands `[0, 500)` with
public accounts that appeared as low-rated opponents in cached casual games.

The rating policy is `mixed_rating_proxy_v1`: use the focal player's latest
known rating before the target and the opponent's rating reported after the
target. For opponent-discovery only, the recorded postgame rating identifies
possible low-band accounts; final sample membership uses the focal player's
pregame proxy.

Unknown archive months are marked as history gaps, so a 15-game window cannot
silently cross an uncollected month. The final sampler chooses exactly 150,000
views per half-open rating bracket, deterministically with seed 42.

## Main entry points

- `data_processing.plan_casual_rating_band_queue` selects account-months using
  historical valid-window yields and can exclude already cached account-months.
- `data_processing.plan_casual_opponent_month_roster` selects one observed
  opponent account-month per username for additional low-band coverage.
- `data_processing.collect --direct-months` requests only the chosen monthly
  archive URLs, uses a persistent HTTP session and gzip, and backs off on 429.
- `data_processing.build_casual_rating_band_dataset` merges cached archives,
  excludes TT targets, validates rolling windows, and writes exact-size files.

## Output

On Catadragon, the six files are under:

```text
~/game_predictor/datasets/experiments/casual_2026_all_rating_bands_seed42_v2/buckets/
```

Each band directory contains `train.bin` with 150,000 views. The aggregate
counts, labels, monthly distribution and collection totals are in
[`summary.md`](../reports/casual_2026_all_rating_bands_seed42/summary.md).
