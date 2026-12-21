# T0L → T15L draw/winner loss decomposition

Validation: 7,724 games, 8,993 views (6,455 single-view; 1,269 dual-view).
Only existing seed-42 2025 archive-derived validation predictions were used. No model was trained or tuned; no 2026 data was read.

| Metric | T0L | T15L | Gain (T0L − T15L) | paired 95% date-block interval |
|---|---:|---:|---:|---:|
| Total Log Loss | 0.798078162 | 0.794835370 | +0.003242792 | [+0.001151466, +0.005382324] |
| Draw component, all games | 0.312385114 | 0.311466549 | +0.000918565 | [-0.000169265, +0.001777128] |
| Winner component, all games | 0.485693048 | 0.483368821 | +0.002324227 | [+0.000821343, +0.004003822] |
| Draw binary Brier | 0.086298142 | 0.086093217 | +0.000204924 | [-0.000037987, +0.000414025] |

## Where the draw-term gain comes from

Draw loss contribution on actual draws: +0.006317890 per all game.
Draw loss contribution on decisive games: -0.005399325 per all game.
Their sum is the draw-term gain: +0.000918565. Winner-term gain is +0.002324227; total gain is +0.003242792.

## Hybrid probability check

| Combination | Draw source | Conditional-winner source | Log Loss | Gain vs T0L |
|---|---|---|---:|---:|
| T0L_original | T0L | T0L | 0.798078162 | +0.000000000 |
| T15L_draw_only | T15L | T0L | 0.797159597 | +0.000918565 |
| T15L_winner_only | T0L | T15L | 0.795753936 | +0.002324227 |
| T15L_full | T15L | T15L | 0.794835370 | +0.003242792 |

## Event-type breakdown

The archive-derived validation pack is mixed. Component gains below use T0L loss minus T15L loss within each event type.
| Event type | Games | Event IDs | T0L LL | T15L LL | Total gain | Draw gain | Winner gain | 95% total-gain date interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| titled_tuesday | 7204 | 9 | 0.800668732 | 0.798624124 | +0.002044608 | +0.000666792 | +0.001377816 | [+0.000258718, +0.003808262] |
| untitled_tuesday | 514 | 8 | 0.762347247 | 0.743071840 | +0.019275408 | +0.004541897 | +0.014733511 | [+0.010746123, +0.027709852] |
| untitled_tuesday_practice | 6 | 1 | 0.748616164 | 0.680214147 | +0.068402017 | -0.007184294 | +0.075586311 | — |

## 24 paired history-length comparisons

See `gains.csv`, `intervals.csv`, and `leave_one_out.csv`. Positive gain is LL(0) − LL(h). These date-block intervals are exploratory; the same validation set was used for checkpoint selection.

## Calibration and event audit

`calibration.csv` contains model-specific draw reliability bins; `primary_groups.csv` splits primary gains by score gap, views, result, UTC date, and eid.
`event_audit.csv` includes raw eid, UTC dates, scored-game counts, archive-candidate counts, and time controls. Official Chess.com PubAPI `tour` links were checked against the supplied read-only archive map.
The archive-candidate counts are not a certified complete official-event universe; no all-event coverage rate is claimed.

The decomposition uses `gain = T0L loss − T15L loss`; positive is improvement. The component identity is checked on every view before aggregation.
