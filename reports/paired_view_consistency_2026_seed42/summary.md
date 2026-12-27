# Paired-view prediction consistency — 2026 test snapshot

For each game with both player views selected, the black player's W/D/L probabilities were reversed into White's perspective and compared with the white player's probabilities. Each matched game contributes one pair. All thirteen G/Gall models share the same matched-game keys.

| Model | Paired games | Same-band pairs | Cross-band pairs | Mean TV | Median TV | P90 TV | Mean |Δ pD| | Class agreement | Same-band mean TV | Cross-band mean TV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G0-500 | 2,295 | 2,109 | 186 | 0.279862 | 0.301505 | 0.324777 | 0.006021 | 8.10% | 0.281560 | 0.260611 |
| G500-1000 | 2,295 | 2,109 | 186 | 0.682575 | 0.752665 | 0.774118 | 0.010018 | 8.41% | 0.690936 | 0.587775 |
| G1000-1500 | 2,295 | 2,109 | 186 | 0.522177 | 0.541932 | 0.560934 | 0.010407 | 3.79% | 0.526792 | 0.469840 |
| G1500-2000 | 2,295 | 2,109 | 186 | 0.281419 | 0.271152 | 0.388880 | 0.007558 | 9.63% | 0.283115 | 0.262180 |
| G2000-2500 | 2,295 | 2,109 | 186 | 0.259369 | 0.270238 | 0.523310 | 0.009670 | 31.24% | 0.264438 | 0.201896 |
| G2500-3000 | 2,295 | 2,109 | 186 | 0.196768 | 0.117199 | 0.597075 | 0.031893 | 63.05% | 0.193431 | 0.234612 |
| GallU | 2,295 | 2,109 | 186 | 0.102416 | 0.048876 | 0.279850 | 0.036620 | 81.83% | 0.105236 | 0.070444 |
| Gall1U | 2,295 | 2,109 | 186 | 0.083323 | 0.029005 | 0.252397 | 0.032795 | 85.49% | 0.085018 | 0.064105 |
| Gall2U | 2,295 | 2,109 | 186 | 0.098285 | 0.041459 | 0.286989 | 0.033429 | 81.00% | 0.100679 | 0.071140 |
| Gall3U | 2,295 | 2,109 | 186 | 0.097529 | 0.043996 | 0.276722 | 0.033800 | 82.66% | 0.099306 | 0.077374 |
| Gall4U | 2,295 | 2,109 | 186 | 0.099792 | 0.046315 | 0.284787 | 0.032785 | 81.48% | 0.102479 | 0.069327 |
| Gall10U | 2,295 | 2,109 | 186 | 0.103615 | 0.048276 | 0.299886 | 0.036678 | 84.10% | 0.106372 | 0.072356 |
| Gall5U | 2,295 | 2,109 | 186 | 0.095294 | 0.040268 | 0.277891 | 0.033853 | 84.49% | 0.097991 | 0.064707 |
| Gall0U | 2,295 | 2,109 | 186 | 0.017578 | 0.014968 | 0.030698 | 0.004158 | 79.22% | 0.017462 | 0.018893 |
| GallL | 2,295 | 2,109 | 186 | 0.105911 | 0.047173 | 0.307179 | 0.040404 | 83.53% | 0.108204 | 0.079907 |
| GallE | 2,295 | 2,109 | 186 | 0.100077 | 0.047569 | 0.274812 | 0.035048 | 82.35% | 0.101275 | 0.086501 |
| GallC | 2,295 | 2,109 | 186 | 0.102687 | 0.053098 | 0.263405 | 0.033016 | 81.13% | 0.101754 | 0.113261 |

TV is half the L1 distance between the two white-oriented probability vectors. A value of 0 means identical W/D/L probabilities; 1 is the maximum possible distance. The model summary CSV also includes mean absolute W/D/L probability gaps and the number of unpaired games. `paired_game_differences.csv` contains per-game probabilities and loss gaps. `rating_band_pairs.csv` breaks pairs down by the white and black focal-player rating buckets.

This measures prediction consistency between the two available player-history views. It does not merge the predictions or replace the per-view test scores.
