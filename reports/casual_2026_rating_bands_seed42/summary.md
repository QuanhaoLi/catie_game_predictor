# 2026 Casual Blitz Rating Band Dataset

## Collection

- Requested 5,925 distinct account-month archives for 2,261 accounts; 834 accounts needed one month, the median was two months, and the maximum was eight.
- Received 5,916 HTTP 200 responses and 9 HTTP 404 empty months. No archive failures or HTTP 429 responses.
- Reused the existing 2025 index for history. The PubAPI requests targeted only the selected 2026 monthly archive URLs and did not request `/archives` listings.
- Collected 3.63 GB of response data. Across successful requests, mean HTTP time was 0.459 seconds, mean time to first byte was 0.428 seconds, and body transfer averaged 0.030 seconds. JSON parsing used 12.8 seconds, metadata compaction 19.0 seconds, and disk writes 15.3 seconds.

Target views use a 15-game rolling history, focal pregame rating, and opponent postgame rating under `mixed_rating_proxy_v1`.
Targets are rated Standard Blitz games with no tournament marker, starting on 2026-01-01 UTC and finishing before 2026-12-26 UTC (exclusive); all IDs listed in the 2026 Titled Tuesday index are excluded.
The downloaded sample used only selected player-month archive requests. Unknown months are marked as history gaps.

| Focal rating band | Valid views before sampling | Selected views | Games | Accounts | W / D / L |
|---|---:|---:|---:|---:|---:|
| 500-1000 | 191,298 | 150,000 | 149,992 | 616 | 72,610 / 5,520 / 71,870 |
| 1000-1500 | 199,728 | 150,000 | 149,988 | 639 | 72,035 / 5,860 / 72,105 |

The small difference between view and game counts comes from games with two sampled player views. One game ID appears in both rating-band files, once from each player's view.

## Monthly selected views

### 500-1000

| Month | Views |
|---|---:|
| 2026-01 | 7,132 |
| 2026-02 | 6,474 |
| 2026-03 | 7,912 |
| 2026-04 | 14,604 |
| 2026-05 | 16,980 |
| 2026-06 | 15,110 |
| 2026-07 | 14,852 |
| 2026-08 | 12,700 |
| 2026-09 | 16,047 |
| 2026-10 | 15,495 |
| 2026-11 | 11,494 |
| 2026-12 | 11,200 |

### 1000-1500

| Month | Views |
|---|---:|
| 2026-01 | 10,454 |
| 2026-02 | 9,635 |
| 2026-03 | 9,644 |
| 2026-04 | 13,677 |
| 2026-05 | 13,243 |
| 2026-06 | 14,297 |
| 2026-07 | 14,787 |
| 2026-08 | 12,739 |
| 2026-09 | 12,440 |
| 2026-10 | 14,543 |
| 2026-11 | 12,672 |
| 2026-12 | 11,869 |

