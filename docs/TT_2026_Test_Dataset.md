# 2026 Titled Tuesday test dataset

The test builder is separate from the v2 training builder. It is disabled by
default and refuses to start while `dataset-v2.pid` points to a live training
set process. The current 2026 event catalog is
`inputs/events_2026_titled_tuesday.csv`; it contains 49 `test` events and the
previously inspected December 15 event as `seen`. Other event states can be
marked `review` or `excluded` in the catalog.

## Event and game inventory

`data_processing.titled_tuesday.tt2026_events` checks every event against the official PubAPI
tournament profile, then follows all official round URLs and all group URLs.
The profile's short `players` list is retained as one source, while round and
group players are unioned. Group game IDs are globally deduplicated and their
round/group provenance is retained. Cached event, round, and group files keep
only needed names, URLs, rules, time class, time control, and IDs; PGN, FEN,
and move text are removed before persistence.

Event profile status, finish time, rules, time class, 5+0 control, round count,
group errors, duplicate game IDs, and roster counts are audited. Events with
uncertain metadata are assigned `review`; they do not block collection. The
monthly player archives later enrich group game IDs with exact start/end times,
results, and postgame ratings. The group API is the event membership/game-ID
source; the player archive is the completed-game metadata source.

## History collection

Participants are resolved once to stable Chess.com player IDs and then deduped
by player ID and month. For each player's first and last 2026 TT event month,
the initial queue includes the intervening months needed for rolling history.
The builder first uses existing core history (including already-indexed 2024
and 2025 data) and requests no new 2024 archives. It requests the target months,
then adds one earlier available month only for players whose window or lagged
rating is still incomplete. Backfill stops when both target views have 15
continuous prior games and known pregame rating sources, or the configured
2025-01 floor is reached. Missing and failed months remain distinct from
confirmed months with no public archive.

All requests use the existing serial, gzip-enabled persistent client and its
resume cache. `requested_months` limits each account to the planned month set.

## Samples and labels

Only event game IDs from the frozen catalog can become target games. The index
retains their full event/round/group master records even when a game cannot be
matched to a completed player archive or has no usable player view. Standard
Chess Blitz parsing, result/identity/time checks, conflict checks, gap resets,
15-game history requirements, and `lagged_both_v1` pregame rating checks apply
per view. A valid side is retained as a single view if the other side lacks
history; zero-view target games remain in the target master and coverage report.

Feature files contain only raw `float32` `[N,16,7]` arrays. Labels and audit
fields are separate Parquet tables joined by deterministic `sample_id`; no test
normalization is fitted. The target result mask is zero. The builder writes
`test`, `seen`, and `review` feature files, target/round/event/player metadata,
sample index, labels, coverage reports, and checksums under
`datasets/tt2026_v1/`.

The builder does not train a model, run test predictions, or report model
performance.

## Commands

Read-only catalog and progress checks:

```bash
python -m data_processing.titled_tuesday.tt2026 discover --config configs/data/tt2026.json
bash scripts/workflows/status_tt2026_dataset.sh
```

After the training-set pipeline is stopped, explicitly enable execution:

```bash
bash scripts/workflows/run_tt2026_dataset.sh
bash scripts/workflows/resume_tt2026_dataset.sh
bash scripts/workflows/verify_tt2026_dataset.sh
```

`configs/data/tt2026.json` remains `enabled: false` during training-set construction.
