# 2026 Casual Blitz Rating Band Dataset

## Collection

- Requested 17,921 account-month/profile URLs across the original 500–1500 pass and the expansion; 17,906 returned HTTP 200 and 15 were terminal 404s. There were no failed accounts or HTTP 429 responses.
- Reused 82,100 downloaded archive-month records from the existing 2024–2026 index cache. New requests remained serial and targeted exact monthly archive URLs.
- Collected 9.41 GB of response data. Across the runs, JSON parsing used 34.0 seconds, metadata compaction 51.6 seconds, and disk writes 38.4 seconds; HTTP response time dominated.
- The `[0, 500)` expansion included accounts discovered as low-rated opponents in already cached non-tournament games. Their opponent postgame ratings were used only to find candidate accounts; final bracket membership uses each target player's pregame rating proxy.

Target views use a 15-game rolling history, focal pregame rating, and opponent postgame rating under `mixed_rating_proxy_v1`.
Targets are rated Standard Blitz games with no tournament marker, starting on 2026-01-01 UTC and finishing before 2026-12-26 UTC (exclusive); all IDs listed in the 2026 Titled Tuesday index are excluded.
The downloaded sample used only selected player-month archive requests. Unknown months are marked as history gaps.

| Focal rating band | Valid views before sampling | Selected views | Games | Accounts | W / D / L |
|---|---:|---:|---:|---:|---:|
| 0-500 | 593,285 | 150,000 | 149,851 | 3,680 | 74,734 / 5,337 / 69,929 |
| 500-1000 | 430,882 | 150,000 | 149,969 | 2,534 | 70,627 / 5,587 / 73,786 |
| 1000-1500 | 231,821 | 150,000 | 149,993 | 683 | 72,495 / 5,935 / 71,570 |
| 1500-2000 | 179,927 | 150,000 | 149,963 | 500 | 72,046 / 7,204 / 70,750 |
| 2000-2500 | 274,641 | 150,000 | 149,647 | 1,138 | 72,270 / 10,638 / 67,092 |
| 2500-3000 | 761,527 | 150,000 | 148,468 | 1,690 | 70,917 / 13,985 / 65,098 |

All six files contain exactly 150,000 unique `(game_id, player_id)` views. Some target game IDs appear across two brackets when both players' views fall into different rating bands; each occurrence is a different player perspective.

## Monthly selected views

### 0-500

| Month | Views |
|---|---:|
| 2026-01 | 7,986 |
| 2026-02 | 13,256 |
| 2026-03 | 12,462 |
| 2026-04 | 12,443 |
| 2026-05 | 17,000 |
| 2026-06 | 12,510 |
| 2026-07 | 15,385 |
| 2026-08 | 13,911 |
| 2026-09 | 12,227 |
| 2026-10 | 11,202 |
| 2026-11 | 10,943 |
| 2026-12 | 10,675 |

### 500-1000

| Month | Views |
|---|---:|
| 2026-01 | 9,423 |
| 2026-02 | 11,304 |
| 2026-03 | 11,755 |
| 2026-04 | 13,335 |
| 2026-05 | 16,044 |
| 2026-06 | 13,467 |
| 2026-07 | 13,323 |
| 2026-08 | 11,749 |
| 2026-09 | 14,587 |
| 2026-10 | 13,924 |
| 2026-11 | 11,722 |
| 2026-12 | 9,367 |

### 1000-1500

| Month | Views |
|---|---:|
| 2026-01 | 9,949 |
| 2026-02 | 8,373 |
| 2026-03 | 9,459 |
| 2026-04 | 14,398 |
| 2026-05 | 12,312 |
| 2026-06 | 13,709 |
| 2026-07 | 15,511 |
| 2026-08 | 12,534 |
| 2026-09 | 12,256 |
| 2026-10 | 14,529 |
| 2026-11 | 13,877 |
| 2026-12 | 13,093 |

### 1500-2000

| Month | Views |
|---|---:|
| 2026-01 | 12,682 |
| 2026-02 | 9,712 |
| 2026-03 | 12,043 |
| 2026-04 | 11,341 |
| 2026-05 | 12,130 |
| 2026-06 | 16,442 |
| 2026-07 | 16,357 |
| 2026-08 | 14,676 |
| 2026-09 | 9,820 |
| 2026-10 | 10,724 |
| 2026-11 | 13,782 |
| 2026-12 | 10,291 |

### 2000-2500

| Month | Views |
|---|---:|
| 2026-01 | 13,701 |
| 2026-02 | 13,524 |
| 2026-03 | 12,709 |
| 2026-04 | 13,122 |
| 2026-05 | 12,710 |
| 2026-06 | 13,663 |
| 2026-07 | 15,367 |
| 2026-08 | 13,349 |
| 2026-09 | 12,056 |
| 2026-10 | 11,529 |
| 2026-11 | 11,929 |
| 2026-12 | 6,341 |

### 2500-3000

| Month | Views |
|---|---:|
| 2026-01 | 13,316 |
| 2026-02 | 12,853 |
| 2026-03 | 12,365 |
| 2026-04 | 12,352 |
| 2026-05 | 13,985 |
| 2026-06 | 13,403 |
| 2026-07 | 13,421 |
| 2026-08 | 13,898 |
| 2026-09 | 13,906 |
| 2026-10 | 13,320 |
| 2026-11 | 11,231 |
| 2026-12 | 5,950 |

## Files

The six packed files are on Catadragon under
`~/game_predictor/datasets/experiments/casual_2026_all_rating_bands_seed42_v2/buckets/`
with one directory per band (`0_500`, `500_1000`, `1000_1500`, `1500_2000`,
`2000_2500`, `2500_3000`). Each `train.bin` is 91.8 MB.

The existing 500–1000 checkpoint's 2026 evaluation, plus the cross-band
1000–1500 check, are summarized in
[`model_eval_2025_N15U_on_2026_500_1000.md`](../casual_2026_rating_bands_seed42/model_eval_2025_N15U_on_2026_500_1000.md).

