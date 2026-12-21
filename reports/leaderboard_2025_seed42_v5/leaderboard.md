# Blitz WDL leaderboard · 2025 development validation

40 unique IDs. The 38 probability models are ranked by unrounded game-equal Log Loss, then Brier, then model ID. B0a/B0b are unranked and appear at the bottom.
The common sample is 7,724 games / 8,993 views, including 1,269 dual-view and 6,455 single-view games. Per-view keys, labels, event IDs, times, and probabilities were checked against the full validation binary.
B1/B2 reuse their saved aligned predictions and parameters. B3 is the legacy alias of T0L, not an additional ID. No 2026 TT data was used.
Training ratings use `mixed_rating_proxy_v1`; the opponent post-game rating in that proxy may be label-related. Validation ratings use `lagged_both_v1`.

| Rank | Model ID | Log Loss ↓ | Brier ↓ | Accuracy ↑ | Macro F1 ↑ | Draw Recall ↑ | Mean TV | Score MSE ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | T15L | 0.794835 | 0.460803 | 68.11% | 47.67% | 0.00% | 0.030273 | 0.165831 |
| 2 | T15U | 0.795633 | 0.461249 | 68.14% | 47.70% | 0.00% | 0.038109 | 0.166087 |
| 3 | T15E | 0.796995 | 0.461807 | 68.13% | 47.68% | 0.00% | 0.035562 | 0.166271 |
| 4 | T5L | 0.797426 | 0.462324 | 68.08% | 47.65% | 0.00% | 0.029569 | 0.166497 |
| 5 | T10E | 0.797601 | 0.462238 | 68.11% | 47.67% | 0.00% | 0.031091 | 0.166386 |
| 6 | T0E | 0.797610 | 0.462648 | 68.02% | 47.61% | 0.00% | 0.023790 | 0.166668 |
| 7 | B6 | 0.797724 | 0.462712 | 68.01% | 47.60% | 0.00% | 0.014709 | 0.166664 |
| 8 | T0U | 0.797737 | 0.462525 | 68.02% | 47.61% | 0.00% | 0.037932 | 0.166542 |
| 9 | T10U | 0.797868 | 0.462279 | 68.03% | 47.62% | 0.00% | 0.029897 | 0.166426 |
| 10 | T10L | 0.797974 | 0.462031 | 68.11% | 47.67% | 0.00% | 0.031201 | 0.166167 |
| 11 | T0L | 0.798078 | 0.462884 | 68.03% | 47.62% | 0.00% | 0.027278 | 0.166719 |
| 12 | B7 | 0.798227 | 0.462757 | 68.02% | 47.61% | 0.00% | 0.021138 | 0.166692 |
| 13 | T15C | 0.798277 | 0.462934 | 67.98% | 47.58% | 0.00% | 0.040540 | 0.166843 |
| 14 | B5 | 0.798631 | 0.463094 | 68.00% | 47.60% | 0.00% | 0.020339 | 0.166773 |
| 15 | T5U | 0.798701 | 0.462746 | 68.02% | 47.61% | 0.00% | 0.032237 | 0.166628 |
| 16 | T10C | 0.798984 | 0.463221 | 68.18% | 47.72% | 0.00% | 0.043400 | 0.166932 |
| 17 | T5C | 0.799388 | 0.463562 | 67.98% | 47.58% | 0.00% | 0.035631 | 0.167061 |
| 18 | T0C | 0.799830 | 0.463689 | 68.03% | 47.62% | 0.00% | 0.013876 | 0.167087 |
| 19 | T5E | 0.800536 | 0.463706 | 68.04% | 47.63% | 0.00% | 0.035343 | 0.166957 |
| 20 | B2 | 0.802260 | 0.464055 | 68.02% | 47.61% | 0.00% | 0.000000 | 0.167047 |
| 21 | B4 | 0.804027 | 0.466158 | 68.01% | 47.60% | 0.00% | 0.029880 | 0.168098 |
| 22 | P10C | 0.805805 | 0.466511 | 68.09% | 47.66% | 0.00% | 0.024240 | 0.167978 |
| 23 | P5C | 0.806918 | 0.466810 | 68.06% | 47.64% | 0.00% | 0.027464 | 0.168009 |
| 24 | P0C | 0.807557 | 0.467928 | 68.02% | 47.61% | 0.00% | 0.025583 | 0.168726 |
| 25 | P5E | 0.808627 | 0.466457 | 68.00% | 47.59% | 0.00% | 0.035504 | 0.167461 |
| 26 | P15E | 0.809056 | 0.466379 | 68.05% | 47.63% | 0.00% | 0.021579 | 0.167362 |
| 27 | P0E | 0.809651 | 0.466472 | 68.02% | 47.61% | 0.00% | 0.023848 | 0.167423 |
| 28 | P0L | 0.809781 | 0.465952 | 68.02% | 47.61% | 0.00% | 0.020131 | 0.167189 |
| 29 | P15L | 0.809975 | 0.465852 | 68.05% | 47.63% | 0.00% | 0.017466 | 0.166998 |
| 30 | P10E | 0.810373 | 0.467689 | 68.02% | 47.61% | 0.00% | 0.022999 | 0.168028 |
| 31 | P10L | 0.810433 | 0.466304 | 68.06% | 47.64% | 0.00% | 0.017790 | 0.167171 |
| 32 | P15C | 0.810981 | 0.470240 | 68.11% | 47.67% | 0.00% | 0.040945 | 0.169877 |
| 33 | P5L | 0.813593 | 0.467966 | 68.08% | 47.65% | 0.00% | 0.052606 | 0.167960 |
| 34 | P15U | 0.813961 | 0.467057 | 68.05% | 47.63% | 0.00% | 0.016226 | 0.167447 |
| 35 | P0U | 0.814217 | 0.467592 | 68.03% | 47.62% | 0.00% | 0.008099 | 0.167853 |
| 36 | P5U | 0.814762 | 0.466830 | 68.03% | 47.62% | 0.00% | 0.022121 | 0.167188 |
| 37 | P10U | 0.814924 | 0.467059 | 68.05% | 47.63% | 0.00% | 0.018989 | 0.167290 |
| 38 | B1 | 0.829259 | 0.468528 | 68.02% | 47.61% | 0.00% | 0.000000 | 0.166851 |
| — | B0a | — | — | 68.02% | 47.61% | 0.00% | — | — |
| — | B0b | — | — | — | — | — | — | 0.171108 |

## B4-B7 deltas

Delta is new model minus reference; negative means lower Log Loss for the new model.
| Model | B2 | T0U | T15L |
|---|---:|---:|---:|
| B4 | +0.001766558 | +0.006289759 | +0.009191584 |
| B5 | -0.003629867 | +0.000893335 | +0.003795160 |
| B6 | -0.004536588 | -0.000013386 | +0.002888438 |
| B7 | -0.004032991 | +0.000490211 | +0.003392035 |

B5 is a four-feature CatBoost WDL adaptation with the project-specified hyperparameters; the conceptual reference is Chess.com’s [Fair Play report on outcome prediction for Titled Tuesday](https://www.chess.com/blog/FairPlay/chess-com-fair-play-report-estimating-cheating-rates-in-titled-tuesday).
B4 uses all 300 trees. B5/B6 use their best early-stopping iteration. B7 uses T0U train-only standardization and T0U optimizer, batch, budget, and selection rule.
The validation pack is mixed: titled_tuesday 7204 games, untitled_tuesday 514 games, untitled_tuesday_practice 6 games; see the draw-study event audit. This is the fixed project validation pack, not a pure official-TT-only sample.
`analysis/coverage.csv` has no independent full-event universe, so no all-event coverage rate is claimed. The `analysis/` directory contains full post-evaluation diagnostics.
