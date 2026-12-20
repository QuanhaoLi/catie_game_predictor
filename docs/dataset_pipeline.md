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
uses no fixed delay after successful responses. It still sends one request at a
time and backs off on transient errors or `Retry-After` after HTTP 429. Monthly
response bytes enter a bounded one-worker queue; that worker parses the response,
extracts the PGN time and required headers, discards moves/FEN/TCN, compresses
only Standard Blitz metadata, and writes it atomically. SQLite indexing and
feature construction run after archive downloading finishes.

Live `progress.json` reports successful requests per second, HTTP average and
time-to-headers, body transfer, JSON parse, metadata compaction, disk write time
and bytes, network bytes per second, remaining-request estimate, and dynamic
ETA. The 3-hour goal is measured against these fields; the collector will not
parallelize API requests to force that rate. Time-to-headers combines network
latency and Chess.com server response time, which cannot be separated from the
client alone.

Before final packaging, the pipeline measures unique usable full-2025 targets.
If the frozen 4,858-account cohort is below 5,000,000, it automatically adds
batches of up to 1,000 previously unseen opponents from the 2024 core game
archives, for at most two batches. The order is SHA-256(seed 42), and selection
does not use rating, result, or 2026 information. Expansion accounts are fetched
once by stable player ID and recorded with their source batch. Any remaining
shortfall is reported after the configured batches.

`run_dataset.sh` starts the remote pipeline detached. It downloads 2025 archives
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
development or final-training packs. Core test participants add only their
2026 archives and reuse their already-indexed core history; external event
participants add 2025 and 2026 archives for pregame history. No test path
requests a 2024 archive.

The test builder resolves each tournament roster from its public tournament
profile and round endpoints, then caches only participant names, round URLs,
and roster counts. It maps each game to the frozen event ID from the tournament
URL. A target must be a valid Standard Chess Blitz game, have an unambiguous
player view and result, have no parse errors or metadata conflict, and belong
to a catalog event in 2026. Compact archives omit moves, FEN, and TCN.

The event catalog assigns 49 events to `test` and the previously inspected
December 15 event to `seen`. The packer applies the normal continuous-history
rules: 15 valid earlier games, no crossing a recorded gap, and valid
`lagged_both_v1` pregame ratings for both players. The target result fields are
masked. Incomplete event rosters are listed in the test summary. Final checks
verify finite features, labels, 2026 target dates, zero target-result leakage,
and disjoint `test`/`seen` game IDs. The output is written under
`datasets/blitz_wdl_v2/final_test/`, with counts and roster status in
`reports/test-2026-tt-summary.json`.

Use `status_dataset.sh` for live collection and stage progress, `resume_dataset.sh`
to continue an interrupted run from manifests, and `verify_dataset.sh` after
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
