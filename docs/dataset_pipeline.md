# Dataset v2 pipeline

The frozen SHA-256(seed 42) roster is split into the preserved 500-account pilot
and the disjoint remaining 4,358-account shard. The collector fetches available
2025 months first. It then walks backward through 2024 archive months only until
the earliest 2025 target has 15 valid historical games and a prior rated game.
Each account manifest records the complete available-month list and the fetched
months. HTTP 410 is terminal; persistent HTTP 429 pauses with the successful
month cache intact.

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

`run_dataset.sh` starts the remote pipeline detached. It completes the 2025
download stage, fetches only the needed 2024 warmup, and then indexes the compact
month files. After collection it merges the pilot index, builds postgame rating history, fetches targeted
pregame rating history for 2025 Nov–Dec Titled Tuesday validation opponents
(at most 24 recent archive months per account),
builds the mixed training and lagged validation proxies, and writes development,
Titled Tuesday validation, and full-2025 packs. It then builds stable game-level
subset indexes and reports coverage and integrity checks. It does not start
formal GPU training.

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
accounts. A straight 4,858-account projection is about 4.50 million, so the
automatic expansion is expected to be needed. The first 1,000-account batch
should cover the estimated gap; the second batch is the bounded fallback if the
actual expansion yield is lower.
