# H1 feature and lag ablation · seed 42

Four Gall-sized causal Transformers were trained on the same pre-November 2025 pack and selected on the same October 2025 validation set. Each model has 102,443 parameters and receives current Diff/Mean. The only change is which single historical information is supplied. The 2026 set is the existing six-band casual Blitz sample, 150,000 views per band; no 2026 rows entered training or checkpoint selection.
The 2026 buckets were previously used for temporary Gall1U–Gall4U training copies, which were deleted. These H1 runs use only the original pre-November training pack; the bucket sample is a previously inspected evaluation set.

## Inputs and checkpoints

| Model | Historical input | Original AR3 positions | GPU | Best epoch | October Log Loss |
|---|---|---:|---|---:|---:|
| Gall1U | Full 15-game history reference | Full sequence | Existing | 20 | 0.731484322 |
| H1-ResultOnly | previous game result only | 44, 45, 46 | V100-1 | 18 | 0.773276588 |
| H1-RatingOnly | previous Diff/Mean only | 42, 43, 45, 46 | V100-2 | 20 | 0.730879940 |
| H1-Lag2 | second-most-recent game Diff/Mean/Result | 39–41, 45, 46 | V100-3 | 20 | 0.772578270 |
| H1-Lag5 | fifth-most-recent game Diff/Mean/Result | 30–32, 45, 46 | V100-4 | 20 | 0.772627674 |

Lag2/Lag5 retain their original absolute positions in the 47-token Gall position table. All four runs use seed 42, uniform view weights, batch 16,384, AdamW (`lr=0.0003`, `weight_decay=0.01`), 20 epochs maximum, and patience 4. October validation is 311,077 views across 305,020 target games.

## 2025 October CPU baselines

Logistic Regression and CatBoost use the same seven H1 fields: current Diff/Mean, previous-game Diff/Mean, and a one-hot previous W/D/L result. Logistic Regression standardizes with train-only statistics; CatBoost uses the raw fields. CatBoost selection uses game-equal October Log Loss.
Logistic Regression converged in 13 iterations. CatBoost reached its 1,000-round limit; the best iteration was 999.

| Model | October Log Loss | October Accuracy |
|---|---:|---:|
| H1-LogisticRegression | 0.832145182 | 61.2339% |
| H1-CatBoost | 0.740781049 | 64.2433% |

## 2026 Log Loss by focal-player rating band

Every cell uses game-equal metrics within the indicated 150,000-view bucket. The same game can appear in two buckets through its two player views, so bucket columns are separate populations.

| Model | 0–500 | 500–1000 | 1000–1500 | 1500–2000 | 2000–2500 | 2500–3000 |
|---|---:|---:|---:|---:|---:|---:|
| Gall1U | 0.640362 | 0.651825 | 0.688908 | 0.748523 | 0.803847 | 0.796833 |
| H1-ResultOnly | 0.647539 | 0.660854 | 0.701939 | 0.763370 | 0.840646 | 0.886206 |
| H1-RatingOnly | 0.642254 | 0.653671 | 0.691665 | 0.750873 | 0.803142 | 0.791391 |
| H1-Lag2 | 0.645542 | 0.660375 | 0.699513 | 0.762316 | 0.839340 | 0.885187 |
| H1-Lag5 | 0.645784 | 0.660473 | 0.700219 | 0.762817 | 0.840063 | 0.885962 |
| H1-LogisticRegression | 0.773986 | 0.783991 | 0.796419 | 0.820658 | 0.868235 | 0.900044 |
| H1-CatBoost | 0.639189 | 0.651361 | 0.690015 | 0.748573 | 0.809209 | 0.819259 |

## Log Loss decomposition

For each view, total Log Loss is decomposed exactly into a binary draw term and a conditional winner term. The draw term is `−log(pD)` for a draw and `−log(1−pD)` otherwise. The winner term is zero for a draw; on decisive games it scores the normalized win/loss probabilities `pW/(pW+pL)` and `pL/(pW+pL)`. Each game has total weight one, split across its available views. `analysis.csv` contains both components, draw Brier, and the draw-term contributions from actual draws and decisive games for the October validation set and all six 2026 buckets. `analysis_2026.csv` is the 2026-only subset.

## Readout

- On October validation, H1-RatingOnly is the best of the four new models at 0.730880, 0.000604 below the original Gall1U reference. H1-ResultOnly, H1-Lag2 and H1-Lag5 are all near 0.773, about 0.042 Log Loss higher. In this setup, the previous rating pair carries much more of the useful short-history signal than the previous result alone; the second- and fifth-most-recent full game do not recover the gap.
- On 2026, H1-RatingOnly stays close to the original Gall1U in the lower four bands and is better in the 2000–2500 and 2500–3000 buckets. H1-ResultOnly, H1-Lag2 and H1-Lag5 are worse in all six bands. CatBoost is slightly better in the lower two bands; the original Gall1U is slightly better in 1000–2000; H1-RatingOnly is better than CatBoost in the upper two.
- Logistic Regression is substantially worse than the Transformer and CatBoost on these features. This comparison uses one seed and one October validation set; it does not establish a causal effect of rating changes or game-result order.

## Requested metadata subgroups

The same-opponent exclusion and inter-game time-gap groups are not yet computed. The 2026 bin stores focal player ID and the 15 history game IDs, but not the current opponent ID or prior-game finish time. The source SQLite declared in the bucket manifest (`indexes/casual_2026_bands_seed42.sqlite`) and the matching 2026 monthly archives are absent from A. The existing `indexes/games.sqlite` does not cover this sample. Once the original index is restored, the analysis script will compare current opponent with the previous-game opponent and group the elapsed time from previous-game finish to target start.

## Files

- [2026 full metrics](metrics_2026.csv)
- [October and 2026 draw/winner decomposition](analysis.csv)
- [Draw/winner decomposition](analysis_2026.csv)
- [2026 analysis provenance](analysis_2026.json)
- [CPU baseline metrics](metrics.csv)
- [2026 inference run manifest](run.json)
- [CPU baseline run record](cpu_baselines_run.json)
- Transformer run metadata is under [training](training/)
- Predictions and checkpoints are retained on host A under `~/game_predictor/runs/h1_feature_ablation_seed42/`.
