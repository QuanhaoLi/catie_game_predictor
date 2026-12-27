# Rebuilding training ratings with both sides pregame

## What the current training feature contains

The current `mixed_rating_proxy_v1` target token combines the focal player's latest rated Blitz postgame score from a game finished before the target start with the target opponent's postgame score from the target game. The target W/D/L is masked, but the opponent score can reflect that result.

The 15 historical tokens already use each completed historical game's postgame scores for both players. Those ratings are from games before the target and remain valid historical context. The change needed is the current target pair: replace the opponent's target-game postgame score with that opponent's latest known rated Blitz postgame score whose finish is before the target start.

`data_processing/rating_history.py` already implements this as `lagged_both_v1`. It rejects missing or tied latest sources and records their reasons; it does not fall back to target-game ratings. The 2025 Nov–Dec validation pack already uses this policy. The 2025 development training pack and current 2026 casual buckets use `mixed_rating_proxy_v1`.

## Gall training-pack lineage recovered

On A, `runs/g_train_source_preNov_seed42_v1/pack.json` records the exact source used for the Gall history experiments:

| Field | Recorded value |
|---|---|
| Source SQLite | `indexes/casual_2026_all_bands_seed42.sqlite` |
| Rating policy | `mixed_rating_proxy_v1` |
| Target split | `development` |
| Non-core accounts | Included |
| Tournament targets | Excluded |
| External pre-rating CSV | None (`pre_sha256: null`) |
| Eligible source views | 3,455,092 |
| Source player count | 4,872 |

`runs/g_train_source_preNov_seed42_v1/counts.json` records 12,805,997 owner rows, 162,393 gap resets, 621,030 short-history targets, 408,226 invalid rows, and 443 rows without rating proxies. The resulting Gall manifest records the source SHA-256, then separates October 2025 as validation: 3,144,015 training views and 311,077 validation views, with zero target-game overlap. The Gall training cutoff is 2025-11-01 UTC; its rating policy is still mixed.

This is distinct from the canonical full-v2 development pack, whose configured cohort is 4,858 core accounts and whose development training policy is also mixed. The Gall source SQLite is absent from the current A `indexes/` directory. Its staging bundle contains the final Gall/G binary packs and only `pack.json`/`counts.json` for the source pack; it does not contain the source SQLite or raw account-month archives. The settings, counts, hashes, and rating policy are recoverable, but rebuilding each Gall source row with both pregame ratings requires restoring that SQLite or its underlying archive source.

## A-host audit

The full Gall training pack contains 3,144,015 views and the v2 development pack contains 5,078,912 views, but the source index needed to rebuild them is no longer complete on A:

| Source | Players | Games | Status |
|---|---:|---:|---|
| `indexes/pilot500-training.sqlite` | 500 | 1,323,069 | Complete pilot index; preserved |
| `indexes/games.sqlite` | 76 | 168,599 | Incomplete for the 4,858-account pack |
| `raw/core_remaining` | 198 account manifests | — | Not the full remaining 4,358-account archive set |

I copied `pilot500-training.sqlite` to `runs/rating_policy_lagged_both_pilot500_audit/pilot500.sqlite` and ran the lagged-both proxy builder on the copy for target starts from 2024-01-01 through 2025-11-01 UTC. The original database was left unchanged and no API requests were made.

| Pilot target period | Candidate views | Both-side pregame ready | Missing self rating | Opponent outside indexed cohort | Other missing opponent rating |
|---|---:|---:|---:|---:|---:|
| 2024-01 through 2024-12 | 624,583 | 3,236 | — | — | — |
| 2025-01 through 2025-10 | 571,261 | 2,593 | — | — | — |
| **Total** | **1,195,844** | **5,829** | **572** | **1,189,438** | **5** |

These pilot counts are not an estimate for the complete 4,858-account cohort. They show that an opponent-only supplement against the 500-player index would miss nearly every target opponent.

The audit copy's deduplicated account-month queue contains 441,964 entries for 2024 and 411,366 for 2025 January–October. Another 69,580 November–December 2025 entries were already present for validation. Queue rows are not API requests already made. The current project rule forbids new 2024 archive requests, so unresolved 2024 opponent ratings must be reported and excluded rather than filled from target-game postgame data.

## Full rebuild procedure

1. Restore or reconstruct the complete 4,858-account source index from its backup or existing archive cache. The present A copy is insufficient to join full-pack `(game_id, player_id)` rows to both players and their rating history.
2. Make a versioned working copy of the restored index. Preserve the current mixed-policy packs, checkpoints, and reports.
3. Build each indexed player's rated Standard Blitz postgame history. For every target view, resolve the focal player and opponent separately using `finish < target_start`; reject ambiguous equal-finish records.
4. Build a deduplicated missing-opponent queue keyed by stable player ID and month. Reuse any cached opponent month. For an unresolved opponent, fetch only its target month first; move to earlier months only when that month contains no eligible pre-target rating. Keep API requests serial.
5. Do not request new 2024 archives. If an existing 2024 cache does not resolve a target opponent, record that view as missing. Do not fall back to target-game ratings.
6. Repack to a new `lagged_both` dataset directory with the same target IDs, history windows, labels, seed, and split dates. Verify `self_source_end < target_start` and `opp_source_end < target_start` for every row. Keep invalid and missing counts by month, rating band, and reason.
7. Build the 2026 casual evaluation bins under the same `lagged_both_v1` policy before comparing the retrained model. The current casual bin source index is also absent, so those test bins need the same source restoration or reconstruction.
8. Retrain the affected models from scratch and rerun CPU baselines. Do not reuse checkpoints trained on `mixed_rating_proxy_v1`.

The H1/Gall checkpoints and scores in the existing reports remain results from the mixed-rating training pack. They cannot be relabeled as both-pregame results.
