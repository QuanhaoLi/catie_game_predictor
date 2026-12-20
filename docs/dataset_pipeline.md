# Dataset v2 pipeline

The frozen SHA-256(seed 42) roster is split into the preserved 500-account pilot
and the disjoint remaining 4,358-account shard. Archive months are 2024-01
through 2025-12. The serial collector writes month manifests and checksums and
resumes completed months. HTTP 410 is terminal; persistent HTTP 429 pauses with
the successful-month cache intact.

Before final packaging, the pipeline measures unique usable full-2025 targets.
If the frozen 4,858-account cohort is below 5,000,000, it automatically adds
batches of up to 1,000 previously unseen opponents from the 2024 core game
archives, for at most two batches. The order is SHA-256(seed 42), and selection
does not use rating, result, or 2026 information. Expansion accounts are fetched
once by stable player ID and recorded with their source batch. Any remaining
shortfall is reported after the configured batches.

`run_dataset.sh` starts the remote pipeline detached. The pipeline appends
completed accounts to the SQLite index while the collector runs. After collection
it merges the pilot index, builds postgame rating history, fetches targeted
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

The expected collection time is estimated dynamically from actual account
throughput. The earlier 500-account run took about 2 hours 46 minutes, so the
remaining core shard is expected to take roughly 24–27 hours at the same rate.
Targeted validation history, indexing, rating joins, packing, and checks add
several hours; the final ETA is taken from live progress rather than this
planning estimate.

The pilot's measured full-2025 yield is 463,493 unique packed targets from 500
accounts. A straight 4,858-account projection is about 4.50 million, so the
automatic expansion is expected to be needed. The first 1,000-account batch
should cover the estimated gap; the second batch is the bounded fallback if the
actual expansion yield is lower.
