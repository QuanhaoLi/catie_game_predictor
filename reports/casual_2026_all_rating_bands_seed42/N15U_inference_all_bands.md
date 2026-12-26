# 2025 N15U checkpoint inference across 2026 rating bands

The existing `N15U_500_1000_seed42` checkpoint was run once on each 2026
casual Blitz rating-band test set. No model training was performed. Each set
contains 150,000 player-view rows, and predictions use the focal player's
W/D/L perspective. The metrics below weight each game equally.

| Test rating band | Games | Views | Log Loss ↓ | Brier ↓ | Accuracy ↑ | Macro F1 ↑ | Draw Recall ↑ | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0–500 | 149,851 | 150,000 | 0.651161 | 0.399049 | 66.80% | 0.448336 | 0.000000 | CPU |
| 500–1000 | 149,992 | 150,000 | 0.664317 | 0.408938 | 65.45% | 0.444525 | 0.000000 | CPU |
| 1000–1500 | 149,988 | 150,000 | 0.717763 | 0.444801 | 61.98% | 0.416239 | 0.000000 | CPU |
| 1500–2000 | 149,963 | 150,000 | 1.140811 | 0.721241 | 47.21% | 0.214406 | 0.000000 | CPU |
| 2000–2500 | 149,647 | 150,000 | 1.550236 | 0.877700 | 44.76% | 0.206604 | 0.000000 | V100 `GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6` |
| 2500–3000 | 148,468 | 150,000 | 1.605161 | 0.890299 | 43.38% | 0.201729 | 0.000000 | V100 `GPU-bed5ea67-3159-105e-446d-28dcb1991ede` |

The checkpoint always ranked a decisive result first, so Draw Recall is zero
in every band. Only the 500–1000 row is an in-band evaluation. Scores on the
other brackets are cross-band transfer checks for a model trained only on
500–1000; they are not dedicated models for those brackets. The strong decline
above 1500 Elo is an out-of-band result and should not be read as performance
of models trained on those higher brackets.

All six `predictions.csv` files and machine-readable `metrics.json` files are
on A under `~/game_predictor/runs/casual_2026_eval_source/`. The two prior
evaluations were reused; the four remaining brackets were run in parallel on
two CPUs and two allowlisted V100s.
