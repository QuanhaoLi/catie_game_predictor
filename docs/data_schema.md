# Dataset v2 schema

## SQLite index

`indexes/games.sqlite` is the canonical merged index. It keeps one `games` row per
Chess.com game ID, one `owners` row per candidate player view, archive membership
and gaps, candidate metadata, postgame rating history, and policy-specific sample
decisions. `players.is_core_player=0` identifies players fetched only to resolve
Titled Tuesday validation ratings; those players never become training targets.

`dataset_samples` records each candidate target view and its policy status,
rejection reason, rating values, and rating source IDs/times. `download_queue`
records missing pregame rating work. The index retains rejected targets so
coverage and selection bias can be measured.

## Binary pack

Each `.bin` file is a memory-mapped array of fixed-size records described by
`data_processing.pack.ROW`. The model input is `float32[16, 7]`:

| Column | Meaning |
|---:|---|
| 0 | Player Elo minus opponent Elo |
| 1 | Mean of both Elo values |
| 2 | Win indicator |
| 3 | Draw indicator |
| 4 | Loss indicator |
| 5 | Base time in seconds |
| 6 | Increment in seconds |

Tokens 0–14 are the player's recent valid Standard Blitz games. Token 15 is the
target game, with its result indicators set to zero. Labels use `0=win`,
`1=draw`, `2=loss`, from the target player's perspective. Both views of a game
remain together in every stable-hash subset.

The packed metadata fields include target game ID, player ID, side, target
rating proxy, start time, event ID, and all 15 history game IDs. The binary
layout and schema are recorded in `datasets/blitz_wdl_v2/feature_schema.json`.
