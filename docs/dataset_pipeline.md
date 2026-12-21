# Dataset v2 pipeline

The frozen SHA-256(seed 42) roster is split into the preserved 500-account pilot
and the disjoint remaining 4,358-account shard. The collector fetches available
2025 months for the remaining and expanded core accounts. Existing 2024 pilot
archives and any already-downloaded 2024 shard files are reused as history and
training targets; no new 2024 archive requests are made. Each account manifest
records available months and fetched months. HTTP 410 is terminal; persistent
HTTP 429 pauses with the successful month cache intact.

For each player, sample generation starts at their earliest continuous valid
history. The first 15 games provide context; each later game creates one
stride-1 target. Windows cross month and year boundaries when the valid history
is continuous. A missing or invalid segment resets that player's window, so
players may contribute different amounts of history and samples.

The PubAPI client keeps one HTTP session, asks for gzip transfer encoding, and
uses no fixed delay after successful responses. A host-local shared lock allows
only one outstanding HTTP request across collector processes on that host, and
a shared cooldown makes every process honor `Retry-After` after HTTP 429. The
lock does not coordinate collectors on separate hosts. Monthly
response bytes enter a bounded queue of eight jobs; four local workers parse
responses, extract PGN time and required headers, discard moves/FEN/TCN, compress
only Standard Blitz metadata, and write it atomically. The worker pool overlaps
local processing with the next serial HTTP request; it never launches parallel
PubAPI requests. SQLite indexing and feature construction run after archive
downloading finishes.

Live `progress.json` reports successful requests per second, HTTP average and
time-to-headers, body transfer, JSON parse, metadata compaction, disk write time
and bytes, network bytes per second, remaining-request estimate, and dynamic
ETA. The 3-hour goal is measured against these fields; the collector will not
parallelize HTTP requests to force that rate. Time-to-headers combines network
latency and Chess.com server response time, which cannot be separated from the
client alone.

Before final packaging, the pipeline measures unique usable full-2025 targets.
If the frozen 4,858-account cohort is below 5,000,000, it automatically adds
batches of up to 1,000 previously unseen opponents from the 2024 core game
archives, for at most two batches. The order is SHA-256(seed 42), and selection
does not use rating, result, or 2026 information. Expansion accounts are fetched
once by stable player ID and recorded with their source batch. Any remaining
shortfall is reported after the configured batches.

`scripts/workflows/run_dataset.sh` starts the remote pipeline detached. It downloads 2025 archives
for the remaining core shard and then indexes the compact month files. After
collection it merges the pilot index, builds postgame rating history, and makes
development training from existing 2024 targets plus 2025 January–October.
Validation uses 2025 November–December with `lagged_both_v1`. Final retraining
uses existing 2024 targets plus all of 2025. Targeted validation opponent
history requests are restricted to 2025 months. It then builds stable game-level
subset indexes and reports each year's unique target games, packed samples, and
players separately for development and final training. It does not start formal
GPU training.

The final test split is 2026 Titled Tuesday. The frozen event catalog is in
`inputs/events_2026_titled_tuesday.csv`; December 15 is marked `seen`. Test data
uses a separate event-specific index and `lagged_both_v1` and must not enter
development or final-training packs. Core test participants reuse their
already-indexed core history. The test queue requests each participant's target
and intervening 2026 months, then backfills one earlier available month at a
time only if a continuous 15-game window or lagged rating is missing. External
participants backfill no earlier than 2025-01. Player-month requests are
deduplicated by stable player ID. No test path requests a 2024 archive.

The test builder validates each public tournament profile, walks all official
round and group endpoints, unions group participants, and deduplicates game
IDs. It caches only participant names, event/round/group URLs, game IDs, and
necessary metadata; it does not persist PGN or FEN. Monthly player archives
enrich target IDs with completed-game times, results, and ratings. A target
must be Standard Chess Blitz with a valid result, time, identity, and no
metadata conflict to produce a sample.

The event catalog assigns 49 events to `test` and the previously inspected
December 15 event to `seen`. The packer applies the 15-game continuous-history
rule and pregame `lagged_both_v1` ratings. It preserves single-view and zero-view
target coverage, masks target results, and separates features from labels.
Reports include event/month/round and double/single/zero-view coverage. Checks
verify finite features, target dates, pregame rating sources, dual-view
symmetry, and split disjointness. See [TT_2026_Test_Dataset.md](TT_2026_Test_Dataset.md)
for the complete layout and command entry points.

Use `scripts/workflows/status_dataset.sh` for live collection and stage progress, `scripts/workflows/resume_dataset.sh`
to continue an interrupted run from manifests, and `scripts/workflows/verify_dataset.sh` after
packaging. The raw archives, SQLite indexes, packed files, progress logs, and
validation supplement files stay outside Git.

The expected collection time is estimated dynamically from successful request
rate and account throughput. A previous remote sample measured about 2 seconds
per HTTP response, so a 5–7 request/second goal may be unreachable on that route
while the API remains serial. `progress.json` separates time to response headers,
body transfer, JSON parsing, compaction, and disk writes. Targeted validation
history, indexing, rating joins, packing, and checks add time after archive
downloads; live progress reports each stage.

The pilot's measured full-2025 yield is 463,493 unique packed targets from 500
accounts, projecting to about 4.50 million 2025 targets at 4,858 accounts. The
existing 500-account 2024 archives contribute another 422,406 unique packed
targets, but these do not count toward the 5-million 2025 budget. The bounded
automatic expansion remains available if the measured 2025 total is short.
