# Blitz WDL · Results
[Back to the project](README.md) · [2025 TT](#2025-titled-tuesday) · [2026 TT](#2026-titled-tuesday) · [Ordinary 3+0](#ordinary-blitz-by-rating) · [History length](#history-length) · [Architecture comparison](#architecture-comparison) · [Experiment setup](#experiment-setup)

## At a glance

I scored 72 entries on each Titled Tuesday (TT) set and 39 on ordinary 3+0. Each section opens with selected scores. Expand the full leaderboard for every evaluated entry. The table below shows the lowest Log Loss in each set and the other metrics for that same model.

| Evaluation | Games | Best by Log Loss | Log Loss ↓ | Brier ↓ | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Nov–Dec 2025 · official TT validation | 7,204 | T15L | 0.798624 | 0.462926 | 67.98% |
| Jan–Dec 2026 · partial TT test | 94,352 | B2 | 0.792633 | 0.462597 | 67.91% |
| Nov–Dec 2025 · ordinary 3+0 | 10,000 | B2 | 0.889908 | 0.557267 | 49.37% |

![Best Log Loss models in the three evaluation cohorts](assets/figures/leaderboard_top_models.png)

History helped in some settings. Adding five recent games to the small causal model (N) improved Log Loss under all four weighting rules in both TT years. On ordinary 3+0, all four comparisons went the other way.

I would start with B2 for a first implementation. This logistic regression needs only the two ratings and the time control. It led the 2026 TT snapshot by 0.000159 Log Loss over the best encoder and also led on ordinary 3+0.

Training uses the focal player's pre-game rating and the opponent's post-game rating as an estimate of the opponent's pre-game rating. I consider that rating difference very small and negligible for this version. Replacing it means querying each opponent's archive to find their last completed game before the target; that would add many serial PubAPI requests, more than I could fit into one weekend. I plan to make that lookup in a future update. Training targets do not overlap evaluation targets; validation and test use both players' pre-game ratings. See [where the ratings come from](#where-the-ratings-come-from).

## Reading the leaderboards
- M/N are large and small causal Transformers. T/P are large and small bidirectional encoders. The number counts previous games. The final letter indicates uniform (U), linear (L), exponential (E) or 2300 cutoff (C) training. See the model registry.
- B identifies the baselines. B2 is the logistic regression using both ratings and the time control. B5 is CatBoost and B6 is XGBoost.
- LL means Log Loss. Lower is better. Each game has the same total weight, even when both players have usable histories. See scoring and metric definitions.
## 2025 Titled Tuesday
T15L led on Log Loss and Brier score. Compared with T0L, adding 15 games of history reduced Log Loss by 0.002045. T15L also finished 0.002503 ahead of XGBoost (B6), the best baseline. T10C had the highest accuracy at 68.05%.

For November and December 2025, I kept 7,204 games from nine verified official events. I excluded 514 Untitled Tuesday games and six practice games from the original validation pack. These scores cover games with at least one verified view. The original pack informed checkpoint selection, so this is a development result.

| LL rank | Selected model | Log Loss ↓ | Brier ↓ | Accuracy ↑ |
| --- | --- | --- | --- | --- |
| 1 | T15L | 0.798624 | 0.462926 | 67.98% |
| 2 | T15U | 0.799357 | 0.463351 | 68.02% |
| 3 | T15E | 0.800129 | 0.463575 | 68.00% |
| 4 | M15L | 0.800194 | 0.463815 | 67.95% |
| 8 | T0L | 0.800669 | 0.464221 | 67.91% |
| 14 | B6 | 0.801127 | 0.464455 | 67.89% |
| 20 | T10C | 0.801505 | 0.464430 | 68.05% |
| 34 | B2 | 0.803581 | 0.464998 | 67.91% |
| — | B0a | — | — | 67.91% |

<details>
<summary>Full 2025 TT leaderboard · 72 entries, 70 probability models</summary>

| Rank | ID | Log Loss ↓ | Brier ↓ | Accuracy ↑ | Macro F1 ↑ | Draw recall ↑ | Mean TV | Score MSE ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | T15L | 0.798624 | 0.462926 | 67.98% | 47.63% | 0.00% | 0.030325 | 0.165615 |
| 2 | T15U | 0.799357 | 0.463351 | 68.02% | 47.66% | 0.00% | 0.038161 | 0.165863 |
| 3 | T15E | 0.800129 | 0.463575 | 68.00% | 47.64% | 0.00% | 0.035707 | 0.165892 |
| 4 | M15L | 0.800194 | 0.463815 | 67.95% | 47.60% | 0.00% | 0.029454 | 0.165905 |
| 5 | T0U | 0.800504 | 0.463997 | 67.91% | 47.57% | 0.00% | 0.038189 | 0.166011 |
| 6 | M10L | 0.800578 | 0.464016 | 67.92% | 47.58% | 0.00% | 0.035690 | 0.165998 |
| 7 | T0E | 0.800647 | 0.464190 | 67.90% | 47.57% | 0.00% | 0.023844 | 0.166166 |
| 8 | T0L | 0.800669 | 0.464221 | 67.91% | 47.58% | 0.00% | 0.027402 | 0.166122 |
| 9 | T10E | 0.800682 | 0.463865 | 67.99% | 47.63% | 0.00% | 0.031235 | 0.165917 |
| 10 | T5L | 0.800890 | 0.464188 | 67.96% | 47.61% | 0.00% | 0.029675 | 0.166151 |
| 11 | M5U | 0.800931 | 0.464503 | 67.91% | 47.58% | 0.00% | 0.031538 | 0.166232 |
| 12 | T10U | 0.801027 | 0.463979 | 67.90% | 47.57% | 0.00% | 0.029982 | 0.165998 |
| 13 | M5L | 0.801050 | 0.464582 | 67.85% | 47.54% | 0.00% | 0.038606 | 0.166315 |
| 14 | B6 | 0.801127 | 0.464455 | 67.89% | 47.56% | 0.00% | 0.014672 | 0.166235 |
| 15 | M15C | 0.801195 | 0.464782 | 67.94% | 47.60% | 0.00% | 0.036788 | 0.166429 |
| 16 | B7 | 0.801376 | 0.464526 | 67.90% | 47.57% | 0.00% | 0.021118 | 0.166321 |
| 17 | M5E | 0.801387 | 0.464579 | 68.01% | 47.65% | 0.00% | 0.036781 | 0.166239 |
| 18 | M0C | 0.801398 | 0.464482 | 67.91% | 47.57% | 0.00% | 0.013713 | 0.166061 |
| 19 | B5 | 0.801454 | 0.464626 | 67.89% | 47.56% | 0.00% | 0.020285 | 0.166271 |
| 20 | T10C | 0.801505 | 0.464430 | 68.05% | 47.67% | 0.00% | 0.043324 | 0.166232 |
| 21 | M10U | 0.801549 | 0.464746 | 67.83% | 47.52% | 0.00% | 0.043158 | 0.166330 |
| 22 | M0E | 0.801583 | 0.464899 | 67.91% | 47.57% | 0.00% | 0.011418 | 0.166357 |
| 23 | M0L | 0.801632 | 0.464716 | 67.91% | 47.57% | 0.00% | 0.039083 | 0.166315 |
| 24 | T10L | 0.801648 | 0.464068 | 67.98% | 47.63% | 0.00% | 0.031231 | 0.165905 |
| 25 | T15C | 0.801792 | 0.464738 | 67.84% | 47.53% | 0.00% | 0.040447 | 0.166441 |
| 26 | T0C | 0.802157 | 0.464788 | 67.92% | 47.58% | 0.00% | 0.013467 | 0.166338 |
| 27 | M15E | 0.802199 | 0.465255 | 67.84% | 47.53% | 0.00% | 0.058976 | 0.166612 |
| 28 | T5U | 0.802204 | 0.464629 | 67.90% | 47.57% | 0.00% | 0.032427 | 0.166292 |
| 29 | M0U | 0.802244 | 0.464890 | 67.91% | 47.57% | 0.00% | 0.052044 | 0.166307 |
| 30 | T5C | 0.802297 | 0.464994 | 67.87% | 47.55% | 0.00% | 0.035739 | 0.166485 |
| 31 | M15U | 0.803118 | 0.465797 | 67.64% | 47.39% | 0.00% | 0.038131 | 0.166800 |
| 32 | M5C | 0.803302 | 0.465547 | 67.95% | 47.60% | 0.00% | 0.036332 | 0.166668 |
| 33 | T5E | 0.803523 | 0.465355 | 67.93% | 47.59% | 0.00% | 0.035486 | 0.166505 |
| 34 | B2 | 0.803581 | 0.464998 | 67.91% | 47.57% | 0.00% | 0.000000 | 0.166226 |
| 35 | M10E | 0.803708 | 0.466162 | 68.01% | 47.65% | 0.00% | 0.060483 | 0.166990 |
| 36 | M10C | 0.804013 | 0.465861 | 68.04% | 47.67% | 0.00% | 0.043845 | 0.166744 |
| 37 | N5C | 0.806986 | 0.467156 | 67.86% | 47.54% | 0.00% | 0.047593 | 0.167228 |
| 38 | N10C | 0.807057 | 0.466950 | 67.87% | 47.54% | 0.00% | 0.041779 | 0.167075 |
| 39 | N5L | 0.807097 | 0.466880 | 67.89% | 47.56% | 0.00% | 0.022936 | 0.166778 |
| 40 | B4 | 0.807734 | 0.468198 | 67.89% | 47.56% | 0.00% | 0.029896 | 0.167832 |
| 41 | N10U | 0.807880 | 0.467407 | 67.89% | 47.56% | 0.00% | 0.026153 | 0.167019 |
| 42 | N15U | 0.807884 | 0.467228 | 67.92% | 47.58% | 0.00% | 0.026947 | 0.166940 |
| 43 | N5U | 0.807890 | 0.468300 | 67.95% | 47.60% | 0.00% | 0.053945 | 0.167740 |
| 44 | P10C | 0.808039 | 0.467592 | 67.98% | 47.62% | 0.00% | 0.024218 | 0.167203 |
| 45 | N5E | 0.808593 | 0.467726 | 67.91% | 47.57% | 0.00% | 0.036852 | 0.167257 |
| 46 | N15C | 0.808665 | 0.468253 | 67.87% | 47.54% | 0.00% | 0.055206 | 0.167744 |
| 47 | N10E | 0.809046 | 0.468288 | 67.93% | 47.59% | 0.00% | 0.026146 | 0.167556 |
| 48 | P5C | 0.809142 | 0.467817 | 67.95% | 47.60% | 0.00% | 0.027390 | 0.167193 |
| 49 | P0C | 0.809384 | 0.468685 | 67.91% | 47.57% | 0.00% | 0.025494 | 0.167789 |
| 50 | N10L | 0.809946 | 0.468606 | 67.88% | 47.56% | 0.00% | 0.036407 | 0.167670 |
| 51 | N0L | 0.809995 | 0.468747 | 67.93% | 47.59% | 0.00% | 0.041232 | 0.167559 |
| 52 | N15L | 0.810264 | 0.469037 | 67.93% | 47.59% | 0.00% | 0.025688 | 0.167986 |
| 53 | P5E | 0.810923 | 0.467495 | 67.88% | 47.55% | 0.00% | 0.035525 | 0.166656 |
| 54 | N0C | 0.811177 | 0.470241 | 67.95% | 47.60% | 0.00% | 0.014111 | 0.168538 |
| 55 | N0U | 0.811323 | 0.469610 | 67.91% | 47.57% | 0.00% | 0.017710 | 0.167988 |
| 56 | P15E | 0.811931 | 0.467823 | 67.93% | 47.59% | 0.00% | 0.021350 | 0.166757 |
| 57 | P0E | 0.812272 | 0.467733 | 67.91% | 47.57% | 0.00% | 0.023718 | 0.166740 |
| 58 | P10E | 0.812730 | 0.468884 | 67.91% | 47.57% | 0.00% | 0.022784 | 0.167304 |
| 59 | P15C | 0.812798 | 0.471209 | 67.99% | 47.63% | 0.00% | 0.040944 | 0.169038 |
| 60 | P0L | 0.812924 | 0.467530 | 67.91% | 47.57% | 0.00% | 0.020024 | 0.166668 |
| 61 | P15L | 0.813275 | 0.467520 | 67.93% | 47.59% | 0.00% | 0.017248 | 0.166504 |
| 62 | P10L | 0.813414 | 0.467801 | 67.95% | 47.60% | 0.00% | 0.017567 | 0.166592 |
| 63 | N15E | 0.814923 | 0.471930 | 67.93% | 47.59% | 0.00% | 0.031919 | 0.169264 |
| 64 | N0E | 0.816596 | 0.472609 | 67.92% | 47.58% | 0.00% | 0.036032 | 0.169355 |
| 65 | P5L | 0.817046 | 0.469723 | 67.97% | 47.62% | 0.00% | 0.052358 | 0.167508 |
| 66 | P0U | 0.817994 | 0.469492 | 67.92% | 47.58% | 0.00% | 0.008085 | 0.167482 |
| 67 | P15U | 0.817994 | 0.469106 | 67.93% | 47.59% | 0.00% | 0.016064 | 0.167132 |
| 68 | P5U | 0.818537 | 0.468599 | 67.92% | 47.57% | 0.00% | 0.022068 | 0.166727 |
| 69 | P10U | 0.818812 | 0.468997 | 67.93% | 47.59% | 0.00% | 0.018831 | 0.166914 |
| 70 | B1 | 0.832091 | 0.469639 | 67.91% | 47.57% | 0.00% | 0.000000 | 0.165973 |
| — | B0a | — | — | 67.91% | 47.58% | 0.00% | — | — |
| — | B0b | — | — | — | — | — | — | 0.169366 |

P0U and P15U tie at six decimal places. Their original ordering uses the unrounded scores.
</details>

<details>
<summary>Where did the T15L gain come from?</summary>
I split Log Loss into the cost of predicting draw versus decisive and, on decisive games, the cost of picking the winner. Expressed per game across the official 2025 sample, T15L gained 0.000667 on the draw component and 0.001378 on the winner component. Together they account for the 0.002045 gain over T0L.

The paired 95% date-block bootstrap interval for the total gain was [0.000259, 0.003808]. I treat it as exploratory because the games were drawn from the checkpoint-selection period. All probability models had zero draw recall under argmax on this subset.
</details>

## 2026 Titled Tuesday
B2 led the 2026 test snapshot. The best encoder, T5U, trailed by 0.000159 Log Loss. The best causal model, M5U, trailed by 0.000748. T15L, the 2025 validation leader, ranked 12th.

The round-11 snapshot covers 49 test events from January through December 2026. The 15 December event had already been used in earlier experiments and was marked seen. Of 96,221 target games in the test split, 94,352 (98.06%) had at least one usable view. The other 1,869 had none. The evaluation excluded seen, review and history-only games. The manifest marks this snapshot partial_not_final. All 49 events have already been inspected, so adding missing views would revisit the same events.

| LL rank | Selected model | Log Loss ↓ | Brier ↓ | Accuracy ↑ |
| --- | --- | --- | --- | --- |
| 1 | B2 | 0.792633 | 0.462597 | 67.91% |
| 2 | T5U | 0.792792 | 0.462892 | 67.91% |
| 3 | T15U | 0.792932 | 0.462807 | 67.88% |
| 4 | T10L | 0.793077 | 0.463236 | 67.87% |
| 5 | T15E | 0.793268 | 0.463245 | 67.89% |
| 6 | M5U | 0.793381 | 0.463280 | 67.91% |
| 12 | T15L | 0.793868 | 0.463492 | 67.84% |
| 34 | N10C | 0.796591 | 0.464898 | 67.90% |
| — | B0a | — | — | 67.91% |

<details>
<summary>Full 2026 TT leaderboard · 72 entries, 70 probability models</summary>

| Rank | ID | Log Loss ↓ | Brier ↓ | Accuracy ↑ | Macro F1 ↑ | Draw recall ↑ | Mean TV | Score MSE ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | B2 | 0.792633 | 0.462597 | 67.91% | 47.24% | 0.00% | 0.000000 | 0.173605 |
| 2 | T5U | 0.792792 | 0.462892 | 67.91% | 47.24% | 0.00% | 0.030869 | 0.173787 |
| 3 | T15U | 0.792932 | 0.462807 | 67.88% | 47.22% | 0.00% | 0.036717 | 0.173667 |
| 4 | T10L | 0.793077 | 0.463236 | 67.87% | 47.21% | 0.00% | 0.029816 | 0.174001 |
| 5 | T15E | 0.793268 | 0.463245 | 67.89% | 47.23% | 0.00% | 0.034737 | 0.174013 |
| 6 | M5U | 0.793381 | 0.463280 | 67.91% | 47.25% | 0.01% | 0.029017 | 0.173997 |
| 7 | T10E | 0.793491 | 0.463454 | 67.91% | 47.24% | 0.00% | 0.027900 | 0.174091 |
| 8 | M0E | 0.793645 | 0.463654 | 67.91% | 47.24% | 0.00% | 0.011511 | 0.174178 |
| 9 | T10U | 0.793708 | 0.463628 | 67.90% | 47.23% | 0.00% | 0.028067 | 0.174199 |
| 10 | B7 | 0.793796 | 0.463505 | 67.89% | 47.23% | 0.00% | 0.018123 | 0.174076 |
| 11 | M5E | 0.793798 | 0.463686 | 67.89% | 47.23% | 0.00% | 0.035150 | 0.174207 |
| 12 | T15L | 0.793868 | 0.463492 | 67.84% | 47.19% | 0.00% | 0.030506 | 0.174039 |
| 13 | T0E | 0.793974 | 0.463505 | 67.89% | 47.23% | 0.00% | 0.023397 | 0.174057 |
| 14 | T0U | 0.794179 | 0.463748 | 67.88% | 47.23% | 0.00% | 0.032856 | 0.174178 |
| 15 | T0L | 0.794186 | 0.463860 | 67.88% | 47.23% | 0.00% | 0.022668 | 0.174284 |
| 16 | M15L | 0.794232 | 0.463803 | 67.90% | 47.24% | 0.00% | 0.031274 | 0.174253 |
| 17 | T5C | 0.794268 | 0.463802 | 67.88% | 47.22% | 0.00% | 0.035839 | 0.174237 |
| 18 | T5L | 0.794294 | 0.463591 | 67.89% | 47.23% | 0.00% | 0.027295 | 0.174012 |
| 19 | M0L | 0.794368 | 0.463967 | 67.91% | 47.24% | 0.00% | 0.039954 | 0.174301 |
| 20 | M0U | 0.794627 | 0.464117 | 67.91% | 47.24% | 0.00% | 0.049157 | 0.174397 |
| 21 | M15U | 0.794711 | 0.464191 | 67.80% | 47.21% | 0.06% | 0.034497 | 0.174411 |
| 22 | M10L | 0.794728 | 0.463791 | 67.91% | 47.25% | 0.00% | 0.035711 | 0.174141 |
| 23 | M10E | 0.794783 | 0.464465 | 67.88% | 47.23% | 0.00% | 0.057537 | 0.174598 |
| 24 | M5C | 0.794825 | 0.464176 | 67.90% | 47.24% | 0.00% | 0.036383 | 0.174418 |
| 25 | T15C | 0.795149 | 0.464040 | 67.76% | 47.14% | 0.00% | 0.039977 | 0.174273 |
| 26 | M10C | 0.795202 | 0.464487 | 67.88% | 47.22% | 0.00% | 0.043319 | 0.174579 |
| 27 | M15C | 0.795299 | 0.464612 | 67.90% | 47.24% | 0.00% | 0.034984 | 0.174695 |
| 28 | M5L | 0.795333 | 0.464476 | 67.85% | 47.20% | 0.00% | 0.041083 | 0.174523 |
| 29 | M0C | 0.795391 | 0.464418 | 67.91% | 47.24% | 0.00% | 0.013439 | 0.174529 |
| 30 | M10U | 0.795507 | 0.464583 | 67.83% | 47.23% | 0.06% | 0.042788 | 0.174590 |
| 31 | T10C | 0.795729 | 0.464478 | 67.90% | 47.24% | 0.00% | 0.040626 | 0.174558 |
| 32 | T0C | 0.795870 | 0.464186 | 67.91% | 47.25% | 0.00% | 0.013864 | 0.174336 |
| 33 | B5 | 0.795960 | 0.464872 | 67.88% | 47.22% | 0.00% | 0.019110 | 0.174761 |
| 34 | N10C | 0.796591 | 0.464898 | 67.90% | 47.24% | 0.00% | 0.047274 | 0.174747 |
| 35 | T5E | 0.796792 | 0.465421 | 67.90% | 47.24% | 0.00% | 0.035343 | 0.175052 |
| 36 | M15E | 0.796798 | 0.465485 | 67.85% | 47.21% | 0.01% | 0.063227 | 0.175044 |
| 37 | N5U | 0.797118 | 0.465751 | 67.90% | 47.24% | 0.00% | 0.050647 | 0.175166 |
| 38 | B6 | 0.797123 | 0.464842 | 67.91% | 47.24% | 0.00% | 0.014617 | 0.174601 |
| 39 | N15U | 0.797315 | 0.465850 | 67.91% | 47.24% | 0.00% | 0.029693 | 0.175115 |
| 40 | P15L | 0.797401 | 0.464257 | 67.91% | 47.24% | 0.00% | 0.018868 | 0.173991 |
| 41 | P0L | 0.797478 | 0.464494 | 67.91% | 47.25% | 0.00% | 0.018052 | 0.174204 |
| 42 | N5C | 0.797640 | 0.465513 | 67.91% | 47.24% | 0.00% | 0.049196 | 0.175042 |
| 43 | P10C | 0.797702 | 0.465948 | 67.91% | 47.24% | 0.00% | 0.025511 | 0.175165 |
| 44 | N5L | 0.797888 | 0.466057 | 67.91% | 47.24% | 0.00% | 0.023114 | 0.175206 |
| 45 | P15E | 0.797933 | 0.465331 | 67.91% | 47.24% | 0.00% | 0.023055 | 0.174588 |
| 46 | N10U | 0.798069 | 0.466294 | 67.91% | 47.24% | 0.00% | 0.029426 | 0.175345 |
| 47 | N15C | 0.798074 | 0.466068 | 67.91% | 47.24% | 0.00% | 0.061674 | 0.175330 |
| 48 | P10L | 0.798104 | 0.464918 | 67.91% | 47.24% | 0.00% | 0.018727 | 0.174300 |
| 49 | P0E | 0.798310 | 0.465480 | 67.91% | 47.24% | 0.00% | 0.022284 | 0.174684 |
| 50 | P5C | 0.798764 | 0.466370 | 67.90% | 47.24% | 0.00% | 0.028007 | 0.175301 |
| 51 | P5E | 0.799041 | 0.466225 | 67.91% | 47.24% | 0.00% | 0.031772 | 0.174668 |
| 52 | N0L | 0.799081 | 0.466955 | 67.91% | 47.25% | 0.00% | 0.039985 | 0.175583 |
| 53 | P15U | 0.799590 | 0.464594 | 67.91% | 47.24% | 0.00% | 0.016121 | 0.174046 |
| 54 | N5E | 0.799661 | 0.467008 | 67.91% | 47.25% | 0.00% | 0.033279 | 0.175718 |
| 55 | P0U | 0.799946 | 0.465085 | 67.91% | 47.25% | 0.00% | 0.006818 | 0.174387 |
| 56 | N0U | 0.800019 | 0.467883 | 67.91% | 47.24% | 0.00% | 0.016415 | 0.176058 |
| 57 | P5L | 0.800037 | 0.465782 | 67.90% | 47.24% | 0.00% | 0.049915 | 0.174707 |
| 58 | P10U | 0.800077 | 0.464570 | 67.91% | 47.24% | 0.00% | 0.018275 | 0.173938 |
| 59 | P10E | 0.800274 | 0.467158 | 67.91% | 47.24% | 0.00% | 0.023046 | 0.175518 |
| 60 | P5U | 0.800284 | 0.464604 | 67.91% | 47.24% | 0.00% | 0.021687 | 0.173953 |
| 61 | N10E | 0.800494 | 0.467662 | 67.91% | 47.24% | 0.00% | 0.025571 | 0.176069 |
| 62 | P0C | 0.801094 | 0.468147 | 67.91% | 47.24% | 0.00% | 0.023939 | 0.176256 |
| 63 | N0C | 0.801338 | 0.468626 | 67.91% | 47.24% | 0.00% | 0.014366 | 0.176502 |
| 64 | B4 | 0.802922 | 0.468616 | 67.89% | 47.23% | 0.00% | 0.031789 | 0.176550 |
| 65 | P15C | 0.803093 | 0.469379 | 67.91% | 47.25% | 0.00% | 0.045892 | 0.176862 |
| 66 | N0E | 0.803624 | 0.469922 | 67.91% | 47.24% | 0.00% | 0.036892 | 0.176981 |
| 67 | N10L | 0.804364 | 0.469612 | 67.91% | 47.25% | 0.00% | 0.037913 | 0.177015 |
| 68 | N15L | 0.804641 | 0.469583 | 67.92% | 47.25% | 0.00% | 0.029046 | 0.177047 |
| 69 | N15E | 0.808654 | 0.472201 | 67.91% | 47.24% | 0.00% | 0.031962 | 0.178273 |
| 70 | B1 | 0.810672 | 0.465804 | 67.91% | 47.24% | 0.00% | 0.000000 | 0.173649 |
| — | B0a | — | — | 67.91% | 47.25% | 0.0125% | — | — |
| — | B0b | — | — | — | — | — | — | 0.178669 |

Accuracy and macro F1 are shown to two decimal places. B0a has a small nonzero draw recall because it predicts a draw for equal ratings.
</details>

<details>
<summary>How closely did the two player views agree?</summary>
Two-view games made up 17.46% of scored games in 2025 and 83.91% in the 2026 snapshot. Mean total variation (TV) compares the White-side and Black-side predictions after expressing both from White's perspective.

| Model | 2025 mean TV | 2026 mean TV |
| --- | --- | --- |
| B2 | 0.000000 | 0.000000 |
| T15L | 0.030325 | 0.030506 |
| M5U | 0.031538 | 0.029017 |
| T5U | 0.032427 | 0.030869 |

B2 agrees by construction. A TV of 0.03 means that moving three percentage points of probability mass would make the two distributions match. This measures agreement. The main ranking assigns equal total weight to each game and does not combine the predictions before scoring.
</details>

## Ordinary Blitz by rating
I used the same two months as the 2025 TT validation set to check how well the models worked outside tournaments. I evaluated 39 entries on 5,000 rated 3+0 games from November 2025 and 5,000 from December 2025. These include all 32 causal models, four encoders (T0U, T15U, T0L and T15L) and three baselines (B0a, B2 and B6).

B2 led on Log Loss and Brier score. M0E led on accuracy. M0E got 4,975 games right, 87 more than the higher-rated-player rule. B2 got 4,937 right and achieved a lower Log Loss. Of the 10,000 games, 718 ended in a draw.

| LL rank | Selected model | Log Loss ↓ | Brier ↓ | Accuracy ↑ |
| --- | --- | --- | --- | --- |
| 1 | B2 | 0.889908 | 0.557267 | 49.37% |
| 2 | N0E | 0.895760 | 0.561318 | 49.43% |
| 3 | M10C | 0.900045 | 0.566242 | 49.24% |
| 4 | N0C | 0.902985 | 0.565480 | 49.26% |
| 5 | M5C | 0.904648 | 0.570079 | 48.74% |
| 15 | M0E | 0.920387 | 0.581296 | 49.75% |
| 20 | B6 | 0.926893 | 0.583952 | 49.65% |
| — | B0a | — | — | 48.88% |

<details>
<summary>Full ordinary 3+0 leaderboard · 39 entries, 38 probability models</summary>

| Rank | ID | Log Loss ↓ | Brier ↓ | Accuracy ↑ | Correct |
| --- | --- | --- | --- | --- | --- |
| 1 | B2 | 0.889908 | 0.557267 | 49.37% | 4,937 |
| 2 | N0E | 0.895760 | 0.561318 | 49.43% | 4,943 |
| 3 | M10C | 0.900045 | 0.566242 | 49.24% | 4,924 |
| 4 | N0C | 0.902985 | 0.565480 | 49.26% | 4,926 |
| 5 | M5C | 0.904648 | 0.570079 | 48.74% | 4,874 |
| 6 | N5C | 0.905681 | 0.569946 | 48.89% | 4,889 |
| 7 | N0L | 0.906901 | 0.571540 | 49.45% | 4,945 |
| 8 | N10C | 0.906942 | 0.570781 | 48.89% | 4,889 |
| 9 | N15C | 0.908532 | 0.571877 | 49.10% | 4,910 |
| 10 | M0C | 0.910507 | 0.575021 | 49.43% | 4,943 |
| 11 | N0U | 0.913313 | 0.576895 | 49.23% | 4,923 |
| 12 | M15C | 0.916910 | 0.577621 | 49.13% | 4,913 |
| 13 | N5E | 0.917609 | 0.580125 | 49.22% | 4,922 |
| 14 | M0L | 0.919924 | 0.580735 | 49.66% | 4,966 |
| 15 | M0E | 0.920387 | 0.581296 | 49.75% | 4,975 |
| 16 | M0U | 0.921808 | 0.580981 | 49.31% | 4,931 |
| 17 | T0L | 0.923577 | 0.582360 | 49.52% | 4,952 |
| 18 | M5E | 0.924272 | 0.585358 | 49.12% | 4,912 |
| 19 | N15E | 0.924857 | 0.584746 | 49.53% | 4,953 |
| 20 | B6 | 0.926893 | 0.583952 | 49.65% | 4,965 |
| 21 | N10E | 0.927508 | 0.586132 | 49.47% | 4,947 |
| 22 | N10L | 0.927674 | 0.585327 | 49.51% | 4,951 |
| 23 | T0U | 0.929679 | 0.587161 | 49.52% | 4,952 |
| 24 | M10E | 0.931112 | 0.589849 | 48.91% | 4,891 |
| 25 | N15L | 0.931886 | 0.587576 | 49.34% | 4,934 |
| 26 | N5L | 0.933306 | 0.590812 | 49.54% | 4,954 |
| 27 | N5U | 0.936079 | 0.590936 | 49.16% | 4,916 |
| 28 | N15U | 0.943851 | 0.595732 | 49.64% | 4,964 |
| 29 | M5L | 0.944419 | 0.596637 | 49.16% | 4,916 |
| 30 | M10L | 0.948864 | 0.597536 | 49.47% | 4,947 |
| 31 | N10U | 0.949385 | 0.597559 | 49.44% | 4,944 |
| 32 | M15E | 0.951166 | 0.601138 | 48.85% | 4,885 |
| 33 | M15L | 0.959873 | 0.604412 | 49.09% | 4,909 |
| 34 | M10U | 0.970749 | 0.606458 | 49.19% | 4,919 |
| 35 | T15L | 0.974276 | 0.608630 | 49.31% | 4,931 |
| 36 | M5U | 0.974738 | 0.611947 | 49.24% | 4,924 |
| 37 | T15U | 0.977397 | 0.606697 | 49.43% | 4,943 |
| 38 | M15U | 0.990698 | 0.617006 | 48.70% | 4,870 |
| — | B0a | — | — | 48.88% | 4,888 |

Each game contributes one view. The number correct is the accuracy multiplied by 10,000. Two-view disagreement is undefined for this sample.
</details>

### How I sampled the games
I selected 50 active accounts in each of ten rating bands from 1100 to just below 3100. Within each band, 25 players contributed games from November 2025 and 25 from December. Each supplied 20 games against 20 different opponents, giving 1,000 games per band. Pairings were unique across the full sample.

The target and its 15 preceding games had to be rated standard 3+0 Blitz with no tournament marker. I used the focal player's last known rating for the band, including the lower endpoint and excluding the upper one. The sample favors active players with verifiable opponents. The equal-band average describes these 500 accounts.

The mean absolute rating difference was 36.22 points. In 9,130 of 10,000 games, the players were less than 100 points apart. The higher-rated-player rule itself went from 67.91% accuracy on 2025 TT to 48.88% here, so the two accuracy figures reflect very different sets of pairings.

![Log Loss by ordinary Blitz rating band](assets/figures/regular_blitz_rating_bands.png)

One possible explanation for the weaker ordinary-Blitz results overall is a dataset-composition mismatch. This evaluation has exactly 1,000 games in each rating band, while training follows the collected player/game mix; Transformers may be sensitive to that difference. I did not have time to test balanced training. The plot also shows `T15L` above `T0L` within all ten bands, so rating mix alone does not explain that history gap. A future experiment will fix the number of training examples per rating bucket and compare it with the current mix. This remains a hypothesis.

<details>
<summary>Ten rating bands · Log Loss, rating gaps and draw rates</summary>
Each band contains 1,000 games. T15L had higher Log Loss than T0L in all ten bands. The last column uses the unrounded per-band scores, with positive values favoring T15L.

| Rating band | Mean absolute gap | Draw rate | B2 LL | T0L LL | T15L LL | T0L − T15L |
| --- | --- | --- | --- | --- | --- | --- |
| 1100–1300 | 13.76 | 3.50% | 0.820624 | 0.879520 | 0.973659 | −0.094140 |
| 1300–1500 | 15.66 | 5.10% | 0.858267 | 0.917088 | 1.005389 | −0.088301 |
| 1500–1700 | 16.93 | 5.10% | 0.860766 | 0.909192 | 0.997227 | −0.088034 |
| 1700–1900 | 20.51 | 6.00% | 0.880989 | 0.932862 | 0.987667 | −0.054804 |
| 1900–2100 | 22.82 | 4.60% | 0.853480 | 0.899108 | 0.938306 | −0.039198 |
| 2100–2300 | 34.86 | 7.50% | 0.906623 | 0.940113 | 0.970297 | −0.030184 |
| 2300–2500 | 36.92 | 8.20% | 0.909943 | 0.933787 | 0.955428 | −0.021641 |
| 2500–2700 | 53.46 | 8.60% | 0.921418 | 0.941447 | 0.955357 | −0.013909 |
| 2700–2900 | 64.10 | 9.40% | 0.907168 | 0.905167 | 0.926189 | −0.021022 |
| 2900–3100 | 83.17 | 13.80% | 0.979802 | 0.977486 | 1.033246 | −0.055760 |

For all 10,000 games, the gain was −0.050699. The paired 95% bootstrap interval was [−0.056370, −0.044996], resampling focal players within each band. The gain remained negative in November (−0.048498) and December (−0.052901). Shared opponents can still link players across groups.
</details>

<details>
<summary>Seven models with detailed rating-band and close-pairing results</summary>
The original seven-model evaluation also logged accuracy by band and scores for the 9,130 games with a rating gap under 100. These breakdowns cover B0a, B2, B6 and four encoders.

Accuracy by band

| Rating band | B0a | B2 | B6 | T0U | T15U | T0L | T15L |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1100–1300 | 48.60% | 49.40% | 49.60% | 48.80% | 48.80% | 48.90% | 48.50% |
| 1300–1500 | 48.20% | 48.40% | 49.60% | 49.30% | 49.50% | 49.40% | 48.70% |
| 1500–1700 | 45.20% | 45.90% | 46.90% | 48.50% | 45.80% | 46.60% | 46.80% |
| 1700–1900 | 46.20% | 47.40% | 49.30% | 46.80% | 46.90% | 47.30% | 49.20% |
| 1900–2100 | 46.10% | 46.90% | 47.20% | 46.10% | 47.90% | 45.90% | 46.20% |
| 2100–2300 | 48.10% | 48.70% | 47.80% | 47.50% | 48.20% | 48.00% | 48.10% |
| 2300–2500 | 49.40% | 49.50% | 49.00% | 49.60% | 49.40% | 49.80% | 49.30% |
| 2500–2700 | 49.50% | 49.90% | 49.20% | 49.70% | 49.60% | 49.80% | 49.70% |
| 2700–2900 | 56.50% | 56.50% | 56.40% | 56.70% | 57.30% | 57.20% | 56.10% |
| 2900–3100 | 51.00% | 51.10% | 51.50% | 52.20% | 50.90% | 52.30% | 50.50% |

Absolute rating gap below 100

| Model | Log Loss ↓ | Brier ↓ | Accuracy ↑ | Correct | Mean P(draw) |
| --- | --- | --- | --- | --- | --- |
| B2 | 0.891874 | 0.560413 | 48.23% | 4,403 | 6.89% |
| T0L | 0.928535 | 0.587735 | 48.39% | 4,418 | 7.47% |
| B6 | 0.931677 | 0.589279 | 48.53% | 4,431 | 8.77% |
| T0U | 0.935408 | 0.593132 | 48.39% | 4,418 | 6.89% |
| T15L | 0.983151 | 0.615875 | 48.16% | 4,397 | 7.14% |
| T15U | 0.986943 | 0.614031 | 48.29% | 4,409 | 7.10% |
| B0a | — | — | 47.69% | 4,354 | — |

The mean absolute gap was 24.76 points. The T0L − T15L Log Loss difference was −0.054616.
</details>

## History length
I calculated gain = Log Loss(0 games) − Log Loss(H games) within each family and weighting rule. A positive gain means history helped. Each cell shows the mean gain across four rules and the number of rules that improved.

![Mean Log Loss gain from history length across M and N models](assets/figures/history_length_gain.png)

| Family | History | 2025 official TT | 2026 TT snapshot | Ordinary 3+0 |
| --- | --- | --- | --- | --- |
| M | 5 | +0.000047 · 3/4 | +0.000174 · 2/4 | −0.018863 · 1/4 |
| M | 10 | −0.000748 · 2/4 | −0.000547 · 1/4 | −0.019536 · 1/4 |
| M | 15 | +0.000038 · 2/4 | −0.000752 · 2/4 | −0.036505 · 0/4 |
| N | 5 | +0.004631 · 4/4 | +0.002939 · 4/4 | −0.018429 · 0/4 |
| N | 10 | +0.003791 · 4/4 | +0.001136 · 3/4 | −0.023138 · 0/4 |
| N | 15 | +0.001839 · 3/4 | −0.001156 · 2/4 | −0.022542 · 0/4 |
| T | 5 | −0.001234 · 0/4 | +0.000016 · 2/4 | — |
| T | 10 | −0.000221 · 1/4 | +0.000551 · 4/4 | — |
| T | 15 | +0.001019 · 4/4 | +0.000748 · 4/4 | — |
| P | 5 | −0.000769 · 2/4 | −0.000325 · 1/4 | — |
| P | 10 | −0.000105 · 1/4 | +0.000168 · 1/4 | — |
| P | 15 | −0.000856 · 1/4 | −0.000297 · 3/4 | — |

A dash marks a family without all four rules in that sample. For T15 on ordinary 3+0, the two available gains were −0.047717 under U and −0.050699 under L.

The small causal model with five games (N5) and the large encoder with 15 games (T15) each improved on their zero-history versions in all eight TT comparisons. Each model had four weighting rules and two years of scores. Across the 24 M/N history comparisons on ordinary 3+0, only M5C and M10C improved on their zero-history counterparts.
<details>
<summary>The eight N5 and T15 comparisons by weighting rule</summary>

| Pair | 2025 TT | 2026 TT snapshot | Ordinary 3+0 |
| --- | --- | --- | --- |
| N0U − N5U | +0.003433 | +0.002901 | −0.022766 |
| N0L − N5L | +0.002898 | +0.001193 | −0.026405 |
| N0E − N5E | +0.008003 | +0.003963 | −0.021849 |
| N0C − N5C | +0.004191 | +0.003698 | −0.002696 |
| T0U − T15U | +0.001147 | +0.001247 | −0.047717 |
| T0L − T15L | +0.002045 | +0.000318 | −0.050699 |
| T0E − T15E | +0.000518 | +0.000706 | — |
| T0C − T15C | +0.000365 | +0.000721 | — |

</details>

<details>
<summary>All history lengths and weighting rules</summary>

### 2025 official TT

| Family | History | U | L | E | C | Mean | Positive |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M | 5 | +0.001313 | +0.000582 | +0.000196 | −0.001904 | +0.000047 | 3/4 |
| M | 10 | +0.000695 | +0.001054 | −0.002125 | −0.002615 | −0.000748 | 2/4 |
| M | 15 | −0.000874 | +0.001438 | −0.000616 | +0.000203 | +0.000038 | 2/4 |
| N | 5 | +0.003433 | +0.002898 | +0.008003 | +0.004191 | +0.004631 | 4/4 |
| N | 10 | +0.003443 | +0.000049 | +0.007550 | +0.004120 | +0.003791 | 4/4 |
| N | 15 | +0.003439 | −0.000269 | +0.001673 | +0.002512 | +0.001839 | 3/4 |
| T | 5 | −0.001700 | −0.000221 | −0.002876 | −0.000140 | −0.001234 | 0/4 |
| T | 10 | −0.000523 | −0.000979 | −0.000035 | +0.000652 | −0.000221 | 1/4 |
| T | 15 | +0.001147 | +0.002045 | +0.000518 | +0.000365 | +0.001019 | 4/4 |
| P | 5 | −0.000543 | −0.004122 | +0.001349 | +0.000242 | −0.000769 | 2/4 |
| P | 10 | −0.000818 | −0.000490 | −0.000458 | +0.001345 | −0.000105 | 1/4 |
| P | 15 | +0.000000 | −0.000351 | +0.000341 | −0.003414 | −0.000856 | 1/4 |

### 2026 TT snapshot

| Family | History | U | L | E | C | Mean | Positive |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M | 5 | +0.001246 | −0.000965 | −0.000153 | +0.000566 | +0.000174 | 2/4 |
| M | 10 | −0.000880 | −0.000360 | −0.001138 | +0.000189 | −0.000547 | 1/4 |
| M | 15 | −0.000084 | +0.000136 | −0.003153 | +0.000092 | −0.000752 | 2/4 |
| N | 5 | +0.002901 | +0.001193 | +0.003963 | +0.003698 | +0.002939 | 4/4 |
| N | 10 | +0.001950 | −0.005283 | +0.003130 | +0.004747 | +0.001136 | 3/4 |
| N | 15 | +0.002704 | −0.005560 | −0.005030 | +0.003264 | −0.001156 | 2/4 |
| T | 5 | +0.001387 | −0.000108 | −0.002818 | +0.001602 | +0.000016 | 2/4 |
| T | 10 | +0.000471 | +0.001109 | +0.000483 | +0.000141 | +0.000551 | 4/4 |
| T | 15 | +0.001247 | +0.000318 | +0.000706 | +0.000721 | +0.000748 | 4/4 |
| P | 5 | −0.000338 | −0.002559 | −0.000731 | +0.002330 | −0.000325 | 1/4 |
| P | 10 | −0.000131 | −0.000626 | −0.001964 | +0.003392 | +0.000168 | 1/4 |
| P | 15 | +0.000356 | +0.000077 | +0.000377 | −0.001999 | −0.000297 | 3/4 |

### Ordinary 3+0

| Family | History | U | L | E | C | Mean | Positive |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M | 5 | −0.052930 | −0.024495 | −0.003885 | +0.005859 | −0.018863 | 1/4 |
| M | 10 | −0.048941 | −0.028940 | −0.010725 | +0.010462 | −0.019536 | 1/4 |
| M | 15 | −0.068890 | −0.039949 | −0.030779 | −0.006403 | −0.036505 | 0/4 |
| N | 5 | −0.022766 | −0.026405 | −0.021849 | −0.002696 | −0.018429 | 0/4 |
| N | 10 | −0.036072 | −0.020773 | −0.031748 | −0.003957 | −0.023138 | 0/4 |
| N | 15 | −0.030538 | −0.024985 | −0.029097 | −0.005547 | −0.022542 | 0/4 |

</details>

## Architecture comparison
I compared models with matching history lengths, weighting rules and training packs. Each cell shows the number of causal models with lower Log Loss, then the mean of causal − encoder over all 16 pairs. Here a negative difference favors the causal model.

| Causal vs. encoder | 2025 TT | 2026 TT snapshot |
| --- | --- | --- |
| M vs. T | 5/16 · +0.000777 | 4/16 · +0.000566 |
| N vs. P | 13/16 · −0.003868 | 7/16 · +0.000965 |

![Paired causal-versus-encoder Log Loss differences](assets/figures/architecture_comparison.png)

The large encoder had a lower mean loss in both years. The small causal model led in 2025, but the small encoder had the lower mean loss in 2026. N10C was the best individual small model in 2026. The N series won three of four cutoff comparisons that year and lost all four exponential comparisons.
<details>
<summary>Architecture differences by training rule and individual configuration</summary>
Here Δ is causal Log Loss minus encoder Log Loss. Negative values favor the causal model. Wins count configurations in which the causal run had lower Log Loss.

| Pair | Weights | 2025 wins | 2025 mean Δ | 2026 wins | 2026 mean Δ |
| --- | --- | --- | --- | --- | --- |
| M − T | All | 5/16 | +0.000777 | 4/16 | +0.000566 |
| M − T | U | 1/4 | +0.001188 | 0/4 | +0.001154 |
| M − T | L | 1/4 | +0.000406 | 0/4 | +0.000809 |
| M − T | E | 1/4 | +0.000974 | 2/4 | +0.000375 |
| M − T | C | 2/4 | +0.000539 | 2/4 | −0.000075 |
| N − P | All | 13/16 | −0.003868 | 7/16 | +0.000965 |
| N − P | U | 4/4 | −0.009590 | 3/4 | −0.001844 |
| N − P | L | 4/4 | −0.004839 | 1/4 | +0.003239 |
| N − P | E | 2/4 | +0.000326 | 0/4 | +0.004219 |
| N − P | C | 3/4 | −0.001370 | 3/4 | −0.001753 |
| Causal | Encoder | 2025 Δ | 2026 Δ |
| M0U | T0U | +0.001740 | +0.000448 |
| M0L | T0L | +0.000963 | +0.000182 |
| M0E | T0E | +0.000936 | −0.000329 |
| M0C | T0C | −0.000759 | −0.000479 |
| M5U | T5U | −0.001273 | +0.000589 |
| M5L | T5L | +0.000160 | +0.001039 |
| M5E | T5E | −0.002136 | −0.002994 |
| M5C | T5C | +0.001005 | +0.000557 |
| M10U | T10U | +0.000522 | +0.001799 |
| M10L | T10L | −0.001070 | +0.001651 |
| M10E | T10E | +0.003026 | +0.001292 |
| M10C | T10C | +0.002508 | −0.000527 |
| M15U | T15U | +0.003761 | +0.001779 |
| M15L | T15L | +0.001570 | +0.000364 |
| M15E | T15E | +0.002070 | +0.003530 |
| M15C | T15C | −0.000597 | +0.000150 |
| N0U | P0U | −0.006671 | +0.000073 |
| N0L | P0L | −0.002929 | +0.001603 |
| N0E | P0E | +0.004324 | +0.005314 |
| N0C | P0C | +0.001793 | +0.000244 |
| N5U | P5U | −0.010647 | −0.003166 |
| N5L | P5L | −0.009949 | −0.002149 |
| N5E | P5E | −0.002330 | +0.000620 |
| N5C | P5C | −0.002156 | −0.001124 |
| N10U | P10U | −0.010932 | −0.002008 |
| N10L | P10L | −0.003468 | +0.006260 |
| N10E | P10E | −0.003684 | +0.000220 |
| N10C | P10C | −0.000982 | −0.001111 |
| N15U | P15U | −0.010110 | −0.002275 |
| N15L | P15L | −0.003011 | +0.007240 |
| N15E | P15E | +0.002992 | +0.010721 |
| N15C | P15C | −0.004133 | −0.005019 |

</details>

## What I would use
For a first version of a pairing predictor, I would start with B2. Once the two ratings and clock settings are available, it can return White's W/D/L probabilities without loading a history window. Before deploying it, I would refit it using strictly earlier rating records for both players and evaluate it on later, unseen events.

The two 2500-rated players in the project overview would get identical odds from B2. The sequence models can distinguish them. On TT, that flexibility sometimes improved the probabilities. The ordinary games show why I would check the intended playing environment before relying on it.

I ran one seed. The history windows include both opponent strength and results, so a gain cannot be attributed to a winning streak alone. The architecture comparison also changes tokenization and clock inputs, and the two model sizes use different training pools.
## Experiment setup
Model IDs · Baselines · Inputs · Data splits · Rating sources · Training · Scoring
### Model IDs
The registry contains 72 unique configurations. Four Transformer families × four history lengths × four weighting rules give 64 models. The other eight entries are baselines.

Read M15L as M for the large causal model, 15 for completed games and L for linear weighting. Its encoder counterpart is T15L. That comparison changes the attention mask, the token format and the clock inputs together.

| Family | Architecture | Parameters | Width | Layers | Heads | FFN width | Training views before filtering |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M | Large causal | 153,731 | 64 | 3 | 4 | 256 | 5,078,912 |
| N | Small causal | 40,003 | 32 | 3 | 4 | 128 | 820,707 |
| T | Large encoder | 151,811 | 64 | 3 | 4 | 256 | 5,078,912 |
| P | Small encoder | 39,043 | 32 | 3 | 4 | 128 | 820,707 |

The suffix controls the training loss. Here r is the focal player's unstandardized rating proxy for the target game.

| U · uniform | L · linear | E · exponential | C · cutoff |
| --- | --- | --- | --- |
| Weight 1 | r / 2000 | 2^((r − 2000) / 500) | Keep r ≥ 2300 at equal weight |

<details>
<summary>All 64 Transformer IDs</summary>

| Family | Games | Uniform | Linear | Exponential | Cutoff |
| --- | --- | --- | --- | --- | --- |
| M | 15 | M15U | M15L | M15E | M15C |
| M | 10 | M10U | M10L | M10E | M10C |
| M | 5 | M5U | M5L | M5E | M5C |
| M | 0 | M0U | M0L | M0E | M0C |
| N | 15 | N15U | N15L | N15E | N15C |
| N | 10 | N10U | N10L | N10E | N10C |
| N | 5 | N5U | N5L | N5E | N5C |
| N | 0 | N0U | N0L | N0E | N0C |
| T | 15 | T15U | T15L | T15E | T15C |
| T | 10 | T10U | T10L | T10E | T10C |
| T | 5 | T5U | T5L | T5E | T5C |
| T | 0 | T0U | T0L | T0E | T0C |
| P | 15 | P15U | P15L | P15E | P15C |
| P | 10 | P10U | P10L | P10E | P10C |
| P | 5 | P5U | P5L | P5E | P5C |
| P | 0 | P0U | P0L | P0E | P0C |

</details>

### Baselines
B2 and B4–B7 share four features from the current pairing. These are rating difference, mean rating, starting time and increment. None of the baselines receives a history window.

| ID | Method | Inputs or configuration |
| --- | --- | --- |
| B0a | Higher-rated player | Predict the favorite, with a draw on equal ratings |
| B0b | Classic Elo | Expected score using the 400-point scale |
| B1 | Symmetric multinomial logistic regression | Rating difference only |
| B2 | Symmetric multinomial logistic regression | Four current features, up to five fitted coefficients |
| B4 | Random forest | 300 trees, depth 12, at least 100 examples per leaf |
| B5 | CatBoost | Depth 6, learning rate 0.05, best iteration index 396 |
| B6 | XGBoost | Depth 6, learning rate 0.05, best iteration index 82 |
| B7 | Multilayer perceptron | 4 → 384 → 384 → 3, GELU, dropout 0.1 |

Older runs use B3 as an alias for T0L. It adds no extra entry. B5 adapts the CatBoost approach in Chess.com's Fair Play report to the four current features.
<details>
<summary>How the rating baselines produce probabilities</summary>
For rating difference d, B0b predicts 1 / (1 + 10^(−d / 400)). A win earns one point, a draw half a point and a loss zero. The same expected score can come from several different W/D/L distributions.

B1 and B2 produce softmax([u, v, −u]). Both learn the slope in u = a × d / 400. B1 uses a constant draw logit v = b. B2 uses v = b + c₁ × z_mean + c₂ × z_base + c₃ × z_increment, with each continuous input standardized on the training data. Swapping the players reverses the sign of u while leaving v unchanged. The two predictions therefore agree exactly once aligned to White.
</details>

### Two ways to read the same games
A view is one prediction based on the history of one player, whom I call the focal player. For each pairing, diff is the focal player's rating minus the opponent's, and mean is the average of the two ratings. Results are always relative to the focal player, even when that player changes color between games.

| Design choice | M and N · causal Transformer | T and P · bidirectional encoder |
| --- | --- | --- |
| One completed game | Three tokens in order, diff, mean, result | One token with seven fields |
| Target game | Two tokens, diff and mean | One token with all three result fields set to zero |
| Clock features | None | Base time and increment in seconds |
| Attention | Each position can read itself and earlier positions | Each position can read the entire window |
| Input length for H previous games | 3H + 2 | H + 1 |
| Position used for prediction | Target mean rating | Target game vector |

Both models predict one result per window. Neither uses player IDs, color, moves, board positions, engine evaluations or elapsed time between games as model inputs. Color is used to express the final prediction from White's perspective.
```mermaid
flowchart TD
    A["Completed games and current pairing"] --> B["M / N · three tokens per completed game"]
    A --> C["T / P · one token per game"]
    B --> D["Causal model reads the final mean token"]
    C --> E["Encoder reads the target position"]
    D --> F["Three logits for the focal player"]
    E --> F
    F --> G["Softmax and alignment to White"]
```
#### Worked input and output
Suppose the focal player won game 15. The recorded ratings after that game were 2300 and 2250. Their next opponent's last known rating is 2320. Both games are 3+0, which gives each player 180 seconds and adds zero seconds per move. These examples show the raw values before standardization.

M/N read each field as a separate token. The final five tokens describe game 15 and the known part of game 16.
… [+50] [2275] [W] [-20] [2310]
With 15 completed games, the sequence contains 45 history tokens and two target tokens. The model reads position 47 and predicts the result that belongs at position 48. At zero history it sees only [-20] [2310].

T/P use one vector per game, ordered as [EloDiff, EloMean, W, D, L, BaseSeconds, IncrementSeconds]. The last two rows of a 16-row input are shown below.
game_15 = [ 50, 2275, 1, 0, 0, 180, 0]  # completed win
game_16 = [-20, 2310, 0, 0, 0, 180, 0]  # target, result hidden
The output head produces one vector of three logits per view. Softmax converts it to probabilities in win, draw, loss order. Here is an illustrative prediction for a Black player. I swap win and loss once to report the answer for White.

| Same prediction | Win | Draw | Loss |
| --- | --- | --- | --- |
| Focal player is Black | 40% | 10% | 50% |
| White's perspective | 50% | 10% | 40% |

{"pW": 0.50, "pD": 0.10, "pL": 0.40}
The most likely result is a White win. If the game ends in a draw, its Log Loss is −ln(0.10) ≈ 2.303. I retain all three probabilities and use argmax only for metrics that require one label.
### Data splits
I downloaded monthly player archives through the Chess.com Published Data API and kept rated standard Blitz. A target is the game whose result the model predicts. All dates below are in UTC.

The cutoff for training games was 1 November 2025 at 00:00 UTC. I assigned games by start time and required every training game to finish before the cutoff. I reserved November and December 2025 for validation and the ordinary Blitz evaluation.

| Split | Target months | Games scored | Views | Purpose |
| --- | --- | --- | --- | --- |
| Training | January–October 2025 (main collection) | — | 5,078,912 full / 820,707 pilot | Fit model weights and input statistics |
| Official TT validation | November–December 2025 | 7,204 | 8,462 | Compare models on nine verified official events |
| TT test snapshot | January–December 2026 | 94,352 | 173,524 | Check performance in a later year across 49 test events, with partial coverage |
| Ordinary rated 3+0 | November–December 2025 | 10,000 | 10,000 | Check performance outside tournaments, with 5,000 games per month |

I also allowed eligible games from the existing 2024 pilot archives. The registry records the size of each training pack but does not identify its earliest game.
#### How I checked for overlap
No training target appears in any evaluation set. I checked for duplicates by game ID so that two views of the same game count as a match.
- 2025 TT. The full training pack and the original 7,724-game validation pack shared zero target game IDs. The 7,204 official TT games are a subset of that validation pack.
- Ordinary 3+0. All 10,000 targets were checked against both the full training pack and the original 2025 validation pack. Zero IDs matched either pack, even though both 2025 evaluations cover the same months.
- 2026 TT. Every scored target falls in 2026, after the training and validation periods. Only the catalog's test split contributes to the scores.
Players can appear in more than one split. A game completed in October can also appear in the history for a November prediction. The split applies to the result being predicted.
<details>
<summary>Checkpoint selection and player views</summary>
M and T used the full development pack. I selected their checkpoints on the original mixed validation set of 7,724 games and 8,993 views. N and P used the 500-account pilot pack and its original 127-game, 187-view validation set. The official 2025 TT results therefore serve as development validation. I scored all four families on the same TT games within each year.

| Evaluation | Single-view games | Dual-view games | Total games | Total views |
| --- | --- | --- | --- | --- |
| Official TT 2025 | 5,946 | 1,258 | 7,204 | 8,462 |
| TT 2026 snapshot | 15,180 | 79,172 | 94,352 | 173,524 |
| Ordinary 3+0 | 10,000 | 0 | 10,000 | 10,000 |

</details>

### Building a window
1. Match the player to their side, deduplicate by game ID and side, and discard the moves.
2. Order each player's eligible games by completion time. Break the window at an unresolved gap or overlap. Every historical game must finish before the target starts.
3. Use the previous 15 completed games for context and keep the target result in a separate label. Slide forward by one game after the target finishes.
4. For shorter windows, keep the latest 10, 5 or 0 completed games. Preserve the target IDs and the original position indices so every history length faces the same games.
```mermaid
flowchart LR
    A["Games 1 through 15"] --> B["Predict game 16"]
    B --> C["Game 16 finishes"]
    C --> D["Games 2 through 16"]
    D --> E["Predict game 17"]
```
### Where the ratings come from
The archive stores end-of-game ratings. Once a historical game has finished, its ratings are available. For the target pairing, training and evaluation used different sources.

| Policy | Focal player's rating | Opponent's rating |
| --- | --- | --- |
| Training · mixed_rating_proxy_v1 | Last known before the target | After the target game |
| Evaluation · lagged_both_v1 | Last known before the target | Last known before the target |

The example below uses the same 2300 vs. 2320 pairing as the input example. Suppose the opponent finishes the game at 2328.

```mermaid
flowchart TD
    A["Focal player before the game · 2300"] --> T["Training inputs"]
    B["Opponent after the game · 2328"] --> T
    A --> V["Evaluation inputs"]
    C["Opponent before the game · 2320"] --> V
    T --> X["diff −28 · mean 2314"]
    V --> Y["diff −20 · mean 2310"]
    classDef proxy fill:#fff4cc,stroke:#b88700,color:#5a4300
    classDef prior fill:#dcfce7,stroke:#15803d,color:#14532d
    class B proxy
    class A,C prior
```
For training, the focal player's value comes from a prior completed game and the opponent value comes from the target game's post-game record. I use that opponent value as an estimate of pre-game strength and consider the difference very small and negligible for this version. Replacing it requires finding the opponent's latest completed game before the target in their own archive. That is a straightforward lookup, but it takes many additional serial PubAPI requests; I did not have time to collect those histories over one weekend. I plan to add it in a future update. The W/D/L target is stored separately and masked in the feature tensor. Evaluation uses both players' ratings from games completed before the target start, and no target game crosses the training, validation or test split.
### Training and checks
I ran independent training jobs on four V100 GPUs with seed 42. API downloads topped out at about 2 MB/s. With limited time for the assignment, I used the archives I could collect by the deadline and chose reasonable starting hyperparameters. I spent the compute budget on matched comparisons with little additional tuning.
<details>
<summary>Training configuration and input checks</summary>

| Setting | Value |
| --- | --- |
| Supervision | One target per window, cross-entropy on the final three logits |
| Transformer blocks | Pre-layer normalization, GELU, dropout 0.1, learned positions |
| Optimizer | AdamW, learning rate 0.0003, weight decay 0.01, gradient norm limit 1.0 |
| Batch and budget | 1,024 views per update, up to 20 passes over the full pack |
| Selection | Lowest game-weighted validation Log Loss, with early stopping |
| U, L, E and C | Sample eligible views uniformly and normalize loss weights to mean 1 over eligible views |
| Inference | Load the selected checkpoint, disable dropout and apply softmax to the logits |

The packed data have shape [batch, 16, 7]. Continuous inputs use the training pack's target-column means and standard deviations. T/P project seven fields into a game embedding. M/N project the two numeric features separately and embed completed results with a three-entry lookup table. The target label stays outside both model inputs.
# H is 0, 5, 10 or 15. x is the raw packed array before standardization.
encoder_rows = x[:, 15-H:16, :]                  # H + 1 game vectors

# M/N use exactly these three arrays. The target has no outcome token.
diff = x[:, 15-H:16, 0]                          # H + 1 rating gaps
mean = x[:, 15-H:16, 1]                          # H + 1 rating means
results = x[:, 15-H:15, 2:5].argmax(axis=-1)     # H completed results
The zero-history slice contains only target metadata. History truncation keeps the final learned positions fixed. The 2300 cutoff applies only to training targets. Every model is evaluated on the same eligible games within each TT set.
</details>

<details>
<summary>Dataset identifiers and checksums</summary>
The validation checksum identifies the mixed development pack from which I extracted the nine official events.

| Pack | Artifact | Views |
| --- | --- | --- |
| Pilot training | datasets/pilot500_40k/development/train/train.bin | 820,707 |
| Full training | datasets/blitz_wdl_v2/development/train/train.bin | 5,078,912 |
| Mixed validation | datasets/blitz_wdl_v2/development/validation_titled_tuesday/valid.bin | 8,993 |
| Ordinary Blitz | Blitz_2025_3p0_10k/balanced.bin | 10,000 |

Recorded SHA-256 checksums
45d270ad638b4e8b6118202229025f23da59569f0fe32db43630bd55c7a72ec4  train.bin (full)
d385a2b4b308894bf80a6ee475e19eaf67be8006e508aa784f839a36801b763c  valid.bin (mixed)
cb341cad68baffe32a3095d5fa0a10d00bac21dd664efba885d8bfd7857b9d5b  balanced.bin
</details>

### Scoring
I rank by Log Loss because the output is a probability distribution. The original runs use unrounded Log Loss, then Brier score, then model ID. The combined tables retain the published order for values that look tied after rounding. B0a returns a class and B0b returns an expected score, so neither receives a W/D/L probability rank.

For a game with two views, I convert both predictions to White's perspective, score them separately and give each half weight. A single view receives full weight. The average of two losses generally differs from the loss of the averaged probabilities.
<details>
<summary>Metric definitions and prediction fields</summary>
Each scored view is keyed by (g, side). The evaluation records the game time t, event ID eid, White-side label y_white and probabilities pW, pD, pL. A dual-view game contributes two rows and one unit of total weight.

| Metric | Calculation | Direction |
| --- | --- | --- |
| Log Loss | Negative natural log of the probability assigned to the observed outcome | Lower |
| Brier score | Sum of squared errors across the three outcome probabilities | Lower |
| Accuracy | Fraction of correct most-likely outcomes | Higher |
| Macro F1 | Mean of the three class F1 scores from the weighted confusion matrix | Higher |
| Draw recall | Fraction of actual draws classified as draws | Higher |
| Score MSE | Mean squared error of P(win) + 0.5 × P(draw) against the actual score | Lower |
| Mean TV | Half the sum of absolute differences between aligned probabilities, averaged over two-view games | Closer to zero means greater agreement |

The combined leaderboards use the saved per-cohort summaries. Differences calculated from displayed scores can vary by one unit in the last decimal place. The same games recur across models, so counts of winning configurations are descriptive.
</details>
Back to the results summary · [Back to the project](README.md)
