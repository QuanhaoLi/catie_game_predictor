# G-series — Rating-band models and 2026 cross-band evaluation

**Seed 42 · 102 historical model × test-band evaluations (36 G + 66 Gall)**

The G series studies whether a 15-game history model trained for a focal-player rating band transfers to other rating bands. This page combines the training record, October validation results, and the complete 2026 casual Blitz test matrix.

## Model design

Each model predicts the focal player’s W/D/L result from the current pairing and up to 15 prior account-view games. The causal AR3 sequence is `[diff, mean, result]` for each historical game, followed by the target `[diff, mean]`. The target result is masked. The G models do not use clock features, moves, positions, player IDs, colors, or tournament IDs as model inputs.

New G models use uniform training-view weights, seed 42, batch size 512, AdamW with learning rate `0.0003` and weight decay `0.01`, up to 10 epochs, and patience 3. Checkpoint selection uses game-equal October validation Log Loss. Architecture width is scaled to the available training set, using approximately 30 training views per parameter as the sizing reference.

| Model | Focal-player bracket | Width | Layers | Heads | FFN | Parameters | Train views | Validation views | Train views / parameter | Best epoch | Best validation Log Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G0-500 | [0,500) | 16 | 1 | 2 | 64 | 4,227 | 156,386 | 10,501 | 36.99 | 10 | 0.660604780 |
| G500-1000 | [500,1000) | 32 | 3 | 4 | 128 | 40,003 | 1,182,272 | 88,432 | 29.55 | Legacy | — |
| G1000-1500 | [1000,1500) | 32 | 2 | 4 | 96 | 23,139 | 803,275 | 76,692 | 34.72 | 10 | 0.712442830 |
| G1500-2000 | [1500,2000) | 24 | 2 | 4 | 96 | 15,867 | 503,987 | 55,082 | 31.77 | 10 | 0.774195867 |
| G2000-2500 | [2000,2500) | 24 | 2 | 4 | 96 | 15,867 | 516,889 | 47,447 | 32.58 | 9 | 0.831059541 |
| G2500-3000 | [2500,3000) | 24 | 2 | 4 | 96 | 15,867 | 523,055 | 65,155 | 32.96 | 10 | 0.875384544 |

`G500-1000` is the existing 40,003-parameter N15U checkpoint, retained at `runs/rating_band_500_1000_seed42/N15U/model.pt`; it was not retrained. Its earlier pack predates the casual-only target filter used for the other new G packs, and its legacy checkpoint-selection score is not restated here. The other five rating-specific G checkpoints were trained from scratch. There is no rating-specific G3000+ model or 3000+ test bucket; the pooled Gall models do include available 3000+ training views.

## Training data boundary

For the five new models, training targets end before `2025-10-01 00:00 UTC`. October 2025 is the temporal validation holdout: `2025-10-01 <= target time < 2025-11-01 UTC`. The hard target cutoff is `2025-11-01 00:00 UTC`. The packs use `mixed_rating_proxy_v1`. Existing cached data were reused; this run made no API requests and downloaded no new 2024 archives. No 2026 test data were used for training or checkpoint selection.

## Gall pooled models

Gall pools all eligible rating bands into one AR3 model family. Its A-hosted pack comes from the canonical non-tournament pre-November source and includes the available 3000+ training views. The source has no duplicate `(game_id, player_id)` target views.

| Rating band | Train views | October validation views |
|---|---:|---:|
| 0–500 | 156,386 | 10,501 |
| 500–1000 | 585,627 | 49,217 |
| 1000–1500 | 803,275 | 76,692 |
| 1500–2000 | 503,987 | 55,082 |
| 2000–2500 | 516,889 | 47,447 |
| 2500–3000 | 523,055 | 65,155 |
| 3000+ | 54,796 | 6,983 |
| **Total** | **3,144,015** | **311,077** |

All four Gall variants use the same 102,443-parameter model: width 52, three layers, four heads, FFN 208, and dropout 0.1. They share the same train and October validation packs, initialization seed 42, and full validation set. The 15-history input is unchanged. `GallC` filters training targets below 2300; its validation still covers all rating bands.

`R` is the focal player’s pre-target rating proxy. Weight ESS is `(sum of weights)^2 / sum of squared weights`.

| Model | Training weight | Active train views | Weight ESS | Best epoch | October Log Loss | October Accuracy | Batch | V100 UUID |
|---|---|---:|---:|---:|---:|---:|---:|---|
| GallU | `1` | 3,144,015 | 3,144,015 | 20 | 0.740537421 | 63.617632% | 16,384 | `GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6` |
| GallL | `R / 2000` | 3,144,015 | 2,591,607 | 20 | 0.738197498 | 63.716314% | 16,384 | `GPU-bed5ea67-3159-105e-446d-28dcb1991ede` |
| GallE | `2^((R − 2000) / 500)` | 3,144,015 | 1,530,052 | 20 | 0.754565361 | 63.019146% | 16,384 | `GPU-57b7239d-a933-1516-848e-7026465e3c47` |
| GallC | `R >= 2300` | 845,848 | 845,848 | 20 | 0.816597543 | 59.151859% | 16,384 | `GPU-f149884f-4989-3f56-23e2-8932c7d466a8` |

The batch probe tried 32,768 first and hit OOM on all four V100s. Batch 16,384 passed on all cards; the four runs used 192 steps per epoch. All four completed 20 epochs. The GallU/L/E/C weight runs in this section were trained on the pre-November G source and did not use 2026 rows. Their cross-band results are below. Four disposable Gall1U–Gall4U copies were briefly trained using the 2026 bucket data and then deleted. The results documented below use the original Gall1U–Gall4U checkpoints from the pre-November training pack.

The per-run checkpoints, histories, and October predictions are under `runs/gall_seed42/<MODEL_ID>/`; logs are under `logs/gall_seed42/`. The copied full output archive is `runs/gall_seed42/gall_seed42_full_results.tar.gz` (SHA-256 `3da82e6f4c093cabd93967cc69d2eaac5b1eb6b28f637c7a1ca59c66f27335ef`). Machine-readable training metrics are in [the Gall summary CSV](reports/gall_seed42/summary.csv), with hashes and run details in [run.json](reports/gall_seed42/run.json). On host A, the first interrupted 4,096-batch preflight is isolated under `runs/gall_seed42/attempt_4096_preflight/` and was not used for these results.

## Gall history-length ablation

GallU (15 games) is the reference. Gall10U, Gall5U, Gall4U, Gall3U, Gall2U, Gall1U, and Gall0U were trained from scratch with uniform weights on the same all-rating train and October validation packs. All training settings stayed fixed except history length. The model keeps the 47-position table and takes its trailing `3H+2` positions, so all variants retain 102,443 parameters.

| Model | History games | Sequence length | Train views | Best epoch | October Log Loss | October Accuracy | Δ Log Loss vs GallU (15) |
|---|---:|---:|---:|---:|---:|---:|---:|
| GallU | 15 | 47 | 3,144,015 | 20 | 0.740537421 | 63.617632% | +0.000000000 |
| Gall10U | 10 | 32 | 3,144,015 | 20 | 0.741922581 | 63.456986% | +0.001385160 |
| Gall5U | 5 | 17 | 3,144,015 | 20 | 0.738635169 | 63.718936% | -0.001902252 |
| Gall4U | 4 | 14 | 3,144,015 | 20 | 0.737403800 | 63.826306% | -0.003133622 |
| Gall3U | 3 | 11 | 3,144,015 | 20 | 0.734296469 | 63.903842% | -0.006240952 |
| Gall2U | 2 | 8 | 3,144,015 | 18 | 0.734847619 | 63.987771% | -0.005689803 |
| Gall1U | 1 | 5 | 3,144,015 | 20 | 0.731484322 | 64.087109% | -0.009053099 |
| Gall0U | 0 | 2 | 3,144,015 | 18 | 0.773511460 | 61.359747% | +0.032974039 |

Gall1U has the lowest October validation Log Loss in this single seed, 0.009053 below the 15-game reference. Gall5U is 0.001902 lower than GallU; Gall10U is 0.001385 higher. This is not enough to identify an optimal history length: the comparison uses one seed and one October holdout.

Gall0U receives only current Diff/Mean and no historical outcome tokens. Gall0U–Gall5U, Gall10U, and Gall1U–Gall4U have all been evaluated on the six 2026 rating-band buckets. The Gall1U–Gall4U evaluation uses their original pre-November checkpoints, not the deleted 2026-trained copies.

- [Gall history-length summary](reports/gall_history_seed42/summary.md)
- [History ablation CSV](reports/gall_history_seed42/summary.csv)
- [History-length run manifest](reports/gall_history_seed42/run.json)
- [Gall1U–Gall4U configs](configs/experiments/gall1_u_seed42.json), [runner](scripts/run_gall_short_history_seed42.py)
- [Gall1U–Gall4U output archive](runs/gall_short_history_seed42/gall_short_history_seed42_results.tar.gz)
- [Gall10U/Gall5U/Gall0U runner](scripts/run_gall_history_ablation_seed42.py)

## H1 feature and lag ablation

Four Gall-sized Transformers isolate which single recent-history signal helps: the previous result, the previous game's ratings, or a full game from the second or fifth lag. Every model also receives the current Diff/Mean. The four 2025 October checkpoints and all six 2026 bucket evaluations are documented in the [H1 report](reports/h1_feature_ablation_seed42/summary.md).

| Model | Previous-game input | October Log Loss | 2026 bucket evaluations |
|---|---|---:|---:|
| H1-ResultOnly | Result | 0.773276588 | 6/6 |
| H1-RatingOnly | Diff/Mean | 0.730879940 | 6/6 |
| H1-Lag2 | Diff/Mean/Result, second-most-recent game | 0.772578270 | 6/6 |
| H1-Lag5 | Diff/Mean/Result, fifth-most-recent game | 0.772627674 | 6/6 |

All four use 102,443 parameters, the same 3,144,015-view pre-November training pack, October validation, and seed 42. The CPU Logistic Regression and CatBoost controls use the full H1 feature set. Same-opponent and time-gap subgroup results await the original 2026 source SQLite, which is not present beside the six bucket bins.

## 2026 test data

The dataset contains rated, non-tournament Standard Blitz, not Titled Tuesday. The manifest scope is games starting on or after `2026-01-01 UTC` and finishing before `2026-12-26 UTC`. Titled Tuesday game IDs were excluded. Each bucket contains exactly 150,000 selected player views, sampled with seed 42; each view has 15 continuous history games. The bucket data were briefly used to train disposable Gall1U–Gall4U copies; those copies and their training artifacts were deleted. The results below use the original Gall1U–Gall4U checkpoints trained on pre-November data. Since the bucket data were used in those discarded runs, this is an exploratory evaluation on a previously inspected dataset, not an untouched blind test. Manifest SHA-256: `5b8887851e851522d3e07edc6960e91027b9cfcaf7245f264b221b68f061de03`.

| Focal-player test band | Views | Distinct target games | Players |
|---|---:|---:|---:|
| 0-500 | 150,000 | 149,851 | 3,680 |
| 500-1000 | 150,000 | 149,969 | 2,534 |
| 1000-1500 | 150,000 | 149,993 | 683 |
| 1500-2000 | 150,000 | 149,963 | 500 |
| 2000-2500 | 150,000 | 149,647 | 1,138 |
| 2500-3000 | 150,000 | 148,468 | 1,690 |

Metrics are game-equal: each game has total weight 1, split across its available player views. All 36 pairs passed checkpoint-hash, data-hash, and denominator checks. Accuracy, Brier, Macro F1, and Draw Recall below use the same 150,000-view test bucket for every model in each column. Comparisons across columns also change the test population.

## Test results

Each cell is one checkpoint evaluated on one 2026 rating bucket. Log Loss and Brier are lower-is-better; Accuracy, Macro F1, and Draw Recall are higher-is-better.

### Log Loss

| Model | 0-500 | 500-1000 | 1000-1500 | 1500-2000 | 2000-2500 | 2500-3000 |
|---|---:|---:|---:|---:|---:|---:|
| G0-500 | 0.671469 | 0.721945 | 0.854324 | 0.910918 | 0.976384 | 1.007091 |
| G500-1000 | 0.651160 | 0.658895 | 0.731047 | 1.140832 | 1.550236 | 1.605161 |
| G1000-1500 | 0.887968 | 0.756696 | 0.697637 | 0.794198 | 1.081490 | 1.155979 |
| G1500-2000 | 0.986683 | 0.974526 | 0.752198 | 0.762141 | 0.872870 | 0.964987 |
| G2000-2500 | 1.039551 | 1.076195 | 1.001617 | 0.846985 | 0.839145 | 0.941553 |
| G2500-3000 | 1.115078 | 1.164421 | 1.145913 | 1.113307 | 0.896662 | 0.878132 |

### Brier score

| Model | 0-500 | 500-1000 | 1000-1500 | 1500-2000 | 2000-2500 | 2500-3000 |
|---|---:|---:|---:|---:|---:|---:|
| G0-500 | 0.404205 | 0.443428 | 0.545023 | 0.578603 | 0.616520 | 0.631725 |
| G500-1000 | 0.399048 | 0.404846 | 0.454636 | 0.721247 | 0.877700 | 0.890299 |
| G1000-1500 | 0.561524 | 0.473674 | 0.429178 | 0.495943 | 0.703233 | 0.741904 |
| G1500-2000 | 0.634685 | 0.639643 | 0.469113 | 0.468028 | 0.539403 | 0.601803 |
| G2000-2500 | 0.666537 | 0.701234 | 0.664174 | 0.539806 | 0.511583 | 0.578059 |
| G2500-3000 | 0.700425 | 0.741293 | 0.740741 | 0.731128 | 0.559540 | 0.527575 |

### Accuracy

| Model | 0-500 | 500-1000 | 1000-1500 | 1500-2000 | 2000-2500 | 2500-3000 |
|---|---:|---:|---:|---:|---:|---:|
| G0-500 | 66.966520% | 64.236275% | 48.593268% | 47.178304% | 44.726590% | 43.382076% |
| G500-1000 | 66.801690% | 65.807600% | 60.729501% | 47.212979% | 44.760670% | 43.383423% |
| G1000-1500 | 54.387358% | 61.454701% | 63.805644% | 57.797257% | 44.836849% | 43.423835% |
| G1500-2000 | 49.840175% | 47.087398% | 59.473109% | 61.270447% | 55.391354% | 44.573578% |
| G2000-2500 | 49.824159% | 47.084064% | 48.341256% | 53.192454% | 58.911305% | 51.284115% |
| G2500-3000 | 49.824159% | 47.084064% | 48.329922% | 48.030514% | 54.095304% | 59.085459% |
### Macro F1

| Model | 0-500 | 500-1000 | 1000-1500 | 1500-2000 | 2000-2500 | 2500-3000 |
|---|---:|---:|---:|---:|---:|---:|
| G0-500 | 45.434619% | 42.702587% | 23.090325% | 21.384840% | 20.606026% | 20.170850% |
| G500-1000 | 44.832158% | 44.703941% | 40.543902% | 21.440582% | 20.660407% | 20.172938% |
| G1000-1500 | 29.038889% | 40.375878% | 43.395176% | 38.029095% | 20.780604% | 20.236354% |
| G1500-2000 | 22.196180% | 21.347006% | 39.181655% | 41.680639% | 37.282363% | 22.820251% |
| G2000-2500 | 22.170060% | 21.341113% | 21.740958% | 32.333927% | 40.717965% | 33.960144% |
| G2500-3000 | 22.170060% | 21.341113% | 21.721813% | 21.630907% | 34.280860% | 43.554876% |
### Draw Recall

| Model | 0-500 | 500-1000 | 1000-1500 | 1500-2000 | 2000-2500 | 2500-3000 |
|---|---:|---:|---:|---:|---:|---:|
| G0-500 | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 0.000000% |
| G500-1000 | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 0.000000% |
| G1000-1500 | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 0.000000% |
| G1500-2000 | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 0.000000% |
| G2000-2500 | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 0.000000% |
| G2500-3000 | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 4.008820% |
## Gall 2026 cross-band inference

GallU/L/E/C and the original pre-November Gall1U/Gall2U/Gall3U/Gall4U/Gall10U/Gall5U/Gall0U checkpoints were run on every 2026 bucket: 66 pairs. All pairs passed checkpoint/data hash checks and used 150,000 views. The four 2026-trained Gall1U–Gall4U copies were deleted; none of the results in this table comes from those copies.

### Log Loss

| Model | 0-500 | 500-1000 | 1000-1500 | 1500-2000 | 2000-2500 | 2500-3000 |
|---|---:|---:|---:|---:|---:|---:|
| GallU | 0.639442 | 0.651553 | 0.689838 | 0.751018 | 0.811466 | 0.820694 |
| Gall1U | 0.640362 | 0.651825 | 0.688908 | 0.748523 | 0.803847 | 0.796833 |
| Gall2U | 0.641036 | 0.652579 | 0.689872 | 0.749944 | 0.806486 | 0.802339 |
| Gall3U | 0.639360 | 0.651776 | 0.688423 | 0.749162 | 0.804747 | 0.803409 |
| Gall4U | 0.640681 | 0.652177 | 0.689857 | 0.751259 | 0.809622 | 0.811829 |
| Gall10U | 0.640003 | 0.652354 | 0.690254 | 0.753053 | 0.813827 | 0.820857 |
| Gall5U | 0.639692 | 0.652114 | 0.689396 | 0.750618 | 0.809480 | 0.815020 |
| Gall0U | 0.647585 | 0.660856 | 0.702218 | 0.763759 | 0.840952 | 0.886463 |
| GallL | 0.643766 | 0.656332 | 0.693683 | 0.754463 | 0.810092 | 0.810582 |
| GallE | 0.658056 | 0.669568 | 0.706152 | 0.766294 | 0.821129 | 0.830461 |
| GallC | 0.803387 | 0.826789 | 0.858740 | 0.840509 | 0.810150 | 0.790741 |

### Brier score

| Model | 0-500 | 500-1000 | 1000-1500 | 1500-2000 | 2000-2500 | 2500-3000 |
|---|---:|---:|---:|---:|---:|---:|
| GallU | 0.391073 | 0.400476 | 0.424022 | 0.460413 | 0.491567 | 0.489066 |
| Gall1U | 0.390567 | 0.399803 | 0.422057 | 0.457719 | 0.485497 | 0.474685 |
| Gall2U | 0.391218 | 0.400252 | 0.422976 | 0.459058 | 0.487543 | 0.477805 |
| Gall3U | 0.390025 | 0.400023 | 0.422200 | 0.458858 | 0.486716 | 0.478724 |
| Gall4U | 0.391119 | 0.400223 | 0.423424 | 0.460108 | 0.490031 | 0.484378 |
| Gall10U | 0.391424 | 0.401142 | 0.424584 | 0.461933 | 0.493005 | 0.489246 |
| Gall5U | 0.390621 | 0.400647 | 0.423320 | 0.459807 | 0.489729 | 0.486402 |
| Gall0U | 0.394410 | 0.404332 | 0.430410 | 0.468747 | 0.512249 | 0.535662 |
| GallL | 0.392831 | 0.402494 | 0.426056 | 0.462508 | 0.490460 | 0.482672 |
| GallE | 0.399995 | 0.408582 | 0.433327 | 0.470691 | 0.498190 | 0.494134 |
| GallC | 0.508401 | 0.525158 | 0.542092 | 0.523913 | 0.491357 | 0.471440 |

### Accuracy

| Model | 0-500 | 500-1000 | 1000-1500 | 1500-2000 | 2000-2500 | 2500-3000 |
|---|---:|---:|---:|---:|---:|---:|
| GallU | 67.184737% | 66.065320% | 64.228997% | 62.181005% | 61.160264% | 62.201619% |
| Gall1U | 67.585135% | 66.161673% | 64.545679% | 62.532425% | 61.785736% | 63.187690% |
| Gall2U | 67.339224% | 66.095326% | 64.355670% | 62.353047% | 61.621683% | 63.034795% |
| Gall3U | 67.562445% | 66.025312% | 64.397005% | 62.340711% | 61.616671% | 62.896382% |
| Gall4U | 67.352904% | 66.032647% | 64.344336% | 62.281696% | 61.403169% | 62.475079% |
| Gall10U | 67.259144% | 65.805933% | 64.109325% | 62.217347% | 61.212052% | 62.209365% |
| Gall5U | 67.381933% | 65.918290% | 64.353336% | 62.248021% | 61.359065% | 62.342390% |
| Gall0U | 66.969523% | 65.932959% | 63.778976% | 61.319459% | 58.915314% | 57.447733% |
| GallL | 66.839727% | 65.786262% | 64.011654% | 62.237018% | 61.398157% | 62.826670% |
| GallE | 66.637860% | 65.761257% | 63.544632% | 61.703554% | 60.974159% | 61.970930% |
| GallC | 56.606896% | 54.904680% | 54.955565% | 59.627041% | 61.556530% | 63.524800% |

### Macro F1

| Model | 0-500 | 500-1000 | 1000-1500 | 1500-2000 | 2000-2500 | 2500-3000 |
|---|---:|---:|---:|---:|---:|---:|
| GallU | 45.596204% | 44.868576% | 43.667627% | 42.483129% | 43.032785% | 49.937183% |
| Gall1U | 45.797058% | 44.929009% | 43.915731% | 42.748984% | 44.746955% | 52.216046% |
| Gall2U | 45.682219% | 44.899691% | 43.785528% | 42.781275% | 44.452265% | 51.634748% |
| Gall3U | 45.728173% | 44.788111% | 43.740397% | 42.589470% | 44.387343% | 51.596149% |
| Gall4U | 45.684227% | 44.857304% | 43.760897% | 42.621679% | 44.003278% | 50.815652% |
| Gall10U | 45.612358% | 44.696347% | 43.574907% | 42.490427% | 42.980933% | 50.061089% |
| Gall5U | 45.633914% | 44.733343% | 43.701623% | 42.437830% | 43.385602% | 50.340958% |
| Gall0U | 45.441945% | 44.729200% | 43.377508% | 41.852760% | 40.713185% | 40.122023% |
| GallL | 45.365021% | 44.689508% | 43.535750% | 42.478365% | 43.815170% | 51.982850% |
| GallE | 45.150335% | 44.463366% | 43.093483% | 42.051507% | 42.321659% | 49.802457% |
| GallC | 34.166731% | 35.601504% | 36.531993% | 40.632932% | 44.226687% | 53.019098% |

### Draw Recall

| Model | 0-500 | 500-1000 | 1000-1500 | 1500-2000 | 2000-2500 | 2500-3000 |
|---|---:|---:|---:|---:|---:|---:|
| GallU | 0.000000% | 0.000000% | 0.000000% | 0.041649% | 1.215490% | 12.973540% |
| Gall1U | 0.000000% | 0.000000% | 0.050548% | 0.069416% | 3.373222% | 16.924523% |
| Gall2U | 0.000000% | 0.000000% | 0.050548% | 0.333195% | 3.043437% | 15.272556% |
| Gall3U | 0.000000% | 0.000000% | 0.168492% | 0.291545% | 3.015170% | 15.572585% |
| Gall4U | 0.000000% | 0.000000% | 0.000000% | 0.124948% | 2.534627% | 14.415847% |
| Gall10U | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 1.125978% | 13.356709% |
| Gall5U | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 1.630076% | 13.678427% |
| Gall0U | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 0.000000% |
| GallL | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 2.223688% | 17.202863% |
| GallE | 0.000000% | 0.000000% | 0.000000% | 0.000000% | 0.273250% | 13.143436% |
| GallC | 0.000000% | 0.000000% | 0.000000% | 0.166597% | 2.732498% | 17.745084% |

Full precision metrics, hashes, game counts, and GPU UUIDs are in [the Gall 66-row summary CSV](reports/gall_2026_test_seed42/summary.csv) and [run manifest](reports/gall_2026_test_seed42/run.json). Predictions are under `runs/gall_2026_test_seed42/results/<MODEL_ID>/<LOW_HIGH>/`.
## Paired-view prediction consistency

For games with both player views present, black-player probabilities were flipped into White's perspective and compared with the white-player probabilities. Both labels agreed for every pair. All 17 G/Gall models share 2,295 paired games: 2,109 same-band and 186 cross-band pairs, among 897,705 distinct sampled games (0.26%). This is a descriptive subset, not a replacement for per-view test metrics.

| Model | Paired games | Mean TV | Median TV | P90 TV | Mean |Δ pD| | Class agreement | Same-band mean TV | Cross-band mean TV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G0-500 | 2,295 | 0.279862 | 0.301505 | 0.324777 | 0.006021 | 8.10% | 0.281560 | 0.260611 |
| G500-1000 | 2,295 | 0.682575 | 0.752665 | 0.774118 | 0.010018 | 8.41% | 0.690936 | 0.587775 |
| G1000-1500 | 2,295 | 0.522177 | 0.541932 | 0.560934 | 0.010407 | 3.79% | 0.526792 | 0.469840 |
| G1500-2000 | 2,295 | 0.281419 | 0.271152 | 0.388880 | 0.007558 | 9.63% | 0.283115 | 0.262180 |
| G2000-2500 | 2,295 | 0.259369 | 0.270238 | 0.523310 | 0.009670 | 31.24% | 0.264438 | 0.201896 |
| G2500-3000 | 2,295 | 0.196768 | 0.117199 | 0.597075 | 0.031893 | 63.05% | 0.193431 | 0.234612 |
| GallU | 2,295 | 0.102416 | 0.048876 | 0.279850 | 0.036620 | 81.83% | 0.105236 | 0.070444 |
| Gall1U | 2,295 | 0.083323 | 0.029005 | 0.252397 | 0.032795 | 85.49% | 0.085018 | 0.064105 |
| Gall2U | 2,295 | 0.098285 | 0.041459 | 0.286989 | 0.033429 | 81.00% | 0.100679 | 0.071140 |
| Gall3U | 2,295 | 0.097529 | 0.043996 | 0.276722 | 0.033800 | 82.66% | 0.099306 | 0.077374 |
| Gall4U | 2,295 | 0.099792 | 0.046315 | 0.284787 | 0.032785 | 81.48% | 0.102479 | 0.069327 |
| Gall10U | 2,295 | 0.103615 | 0.048276 | 0.299886 | 0.036678 | 84.10% | 0.106372 | 0.072356 |
| Gall5U | 2,295 | 0.095294 | 0.040268 | 0.277891 | 0.033853 | 84.49% | 0.097991 | 0.064707 |
| Gall0U | 2,295 | 0.017578 | 0.014968 | 0.030698 | 0.004158 | 79.22% | 0.017462 | 0.018893 |
| GallL | 2,295 | 0.105911 | 0.047173 | 0.307179 | 0.040404 | 83.53% | 0.108204 | 0.079907 |
| GallE | 2,295 | 0.100077 | 0.047569 | 0.274812 | 0.035048 | 82.35% | 0.101275 | 0.086501 |
| GallC | 2,295 | 0.102687 | 0.053098 | 0.263405 | 0.033016 | 81.13% | 0.101754 | 0.113261 |

TV is half the L1 distance between the two white-oriented probability vectors. Gall mean TV ranges from 0.0176 to 0.1059; the rating-specific G models range from 0.1968 to 0.6826. Gall0U has close probability vectors, though its top class differs on some pairs. This describes consistency, not accuracy. The paired subset is small and exploratory.

- [Per-model paired-view summary](reports/paired_view_consistency_2026_seed42/model_summary.csv)
- [Rating-band pair breakdown](reports/paired_view_consistency_2026_seed42/rating_band_pairs.csv)
- [Per-game probability differences](reports/paired_view_consistency_2026_seed42/paired_game_differences.csv)
- [Paired-view analysis script](scripts/analyze_paired_view_consistency.py)
## Full outputs and reproducibility

Each model × bucket pair has a `predictions.csv` with all 150,000 player-view probabilities and a `metrics.json` with game-equal metrics, checkpoint hash, test-data hash, device, and weighted confusion matrix. G-series outputs are under `runs/g_series_2026_test_seed42/results/<MODEL_ID>/<LOW_HIGH>/`; Gall outputs are under `runs/gall_2026_test_seed42/results/<MODEL_ID>/<LOW_HIGH>/`. Both result sets and their logs are available locally under `runs/` and `logs/`; generated run files are Git-ignored. The full G archive is `runs/g_series_2026_test_seed42/full_results.tar.gz` (SHA-256 `3ffd3a0c879b605e2b90f381a037eda7146d0eb550c547a2f1f186031c2596f4`). The full Gall archive is `runs/gall_2026_test_seed42/full_results.tar.gz` (SHA-256 `c219801f1f481dbcd55279f8fbfbb3e4de5c7ec58e1706f0608825fc0b254807`).

- [G-series 36-row metrics CSV](reports/g_series_2026_test_seed42/summary.csv)
- [G-series run manifest and hashes](reports/g_series_2026_test_seed42/run.json)
- [Gall 66-row metrics CSV](reports/gall_2026_test_seed42/summary.csv)
- [Gall run manifest and hashes](reports/gall_2026_test_seed42/run.json)
- [G-series round-robin evaluator](scripts/evaluate_g_series_2026_round_robin.py)
- [Gall round-robin evaluator](scripts/evaluate_gall_2026_round_robin.py)
- [Paired-view consistency analysis](reports/paired_view_consistency_2026_seed42/summary.md)
- [Per-game paired probabilities](reports/paired_view_consistency_2026_seed42/paired_game_differences.csv)
- [Paired-view analysis script](scripts/analyze_paired_view_consistency.py)
- [Training summary](reports/g_series_seed42/summary.md)
- [Gall history-length summary](reports/gall_history_seed42/summary.md)
- [Gall history-length run manifest](reports/gall_history_seed42/run.json)
- [Gall history-length runner](scripts/run_gall_history_ablation_seed42.py)
- [Gall history-length output archive](runs/gall_history_seed42/gall_history_seed42_results.tar.gz)
- [Gall1U–Gall4U output archive](runs/gall_short_history_seed42/gall_short_history_seed42_results.tar.gz)

Run the complete matrix from `~/game_predictor` with all six checkpoints and all six test bins present:

```bash
miniconda3/envs/predictor/bin/python -u scripts/evaluate_g_series_2026_round_robin.py
```

The script validates the four V100 UUIDs and the manifest hashes, assigns the 36 pairs round-robin, exposes one UUID per worker as `cuda:0`, and writes each pair independently so verified results can be reused on a restart.

Run the Gall cross-band matrix with:

```bash
miniconda3/envs/predictor/bin/python -u scripts/evaluate_gall_2026_round_robin.py
```

This schedules all 66 Gall × bucket pairs across the same four V100 UUIDs, reusing verified outputs on restart.

The history-length ablation runner is:

```bash
miniconda3/envs/predictor/bin/python -u scripts/run_gall_history_ablation_seed42.py
```

## Training artifacts

The five newly trained checkpoints and October validation predictions are on host A under `~/game_predictor/runs/g_series_seed42/<MODEL_ID>/`. Training logs are under `~/game_predictor/logs/train_<MODEL_ID>_seed42.log`. The legacy `G500-1000` checkpoint remains at `~/game_predictor/runs/rating_band_500_1000_seed42/N15U/model.pt`.

| New model | Training V100 UUID |
|---|---|
| G0-500 | `GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6` |
| G1000-1500 | `GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6` |
| G1500-2000 | `GPU-bed5ea67-3159-105e-446d-28dcb1991ede` |
| G2000-2500 | `GPU-57b7239d-a933-1516-848e-7026465e3c47` |
| G2500-3000 | `GPU-f149884f-4989-3f56-23e2-8932c7d466a8` |

The four V100s ran the 2026 test matrix in parallel round-robin queues; each card processed one pair at a time. The GTX 750 was not used.
