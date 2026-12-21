# Blitz WDL · Predicting a chess result before the first move

[Full results and leaderboards](RESULTS.md) · [Model IDs](#model-ids) · [Data and evaluation](#data-and-evaluation) · [Usage](#usage)

## Project overview

For a Chess.com take-home assignment, I set out to predict White's chances of winning, drawing or losing a Blitz game using only information available around the pairing. CatBoost and XGBoost were natural baselines: the two ratings and the time control fit a row of data.

As a chess player, I wanted to test a more interesting question. Imagine two players rated 2500. One climbed from 2400; the other fell from 2600. Both are paired against a 2500-rated opponent. **Can the recent sequence of games help predict the next result?**

In Catie, I used a sequence of moves to predict the next move. Here I use a sequence of games to predict the next result. Two designs, two sizes, four history lengths and four weighting rules make 64 Transformer configurations, compared with eight baselines.

| Series | Design | Completed-game input | Target input |
| --- | --- | --- | --- |
| **M / N** | Large / small autoregressive Transformer | Three tokens: rating difference, mean rating, result | Difference and mean, then predict the result token |
| **T / P** | Large / small bidirectional encoder | One seven-field token per game, including clock settings | Current pairing and time control, with result hidden |

Every sequence is built from one player's perspective. Models output win, draw and loss probabilities, which are aligned to White for scoring. They never see moves, positions or player IDs.

However, I had only a few days for this assignment, so I had little time to expand the dataset or debug and tune many additional parameter settings. The Transformers did not perform as well as I had hoped, although the history experiments showed some useful signals. My download speed stayed around 2 MB/s, and building usable examples meant combining several archive and rating-history responses. I kept PubAPI requests serial, which left little time to grow the dataset. This research is ongoing, and I plan to explore more ideas and build more interesting things from it.

## Branches

- `main` is the cleaned, English-language release: organized data-processing and model packages, per-model configs, the M/N AR3 family, OOM backoff and this results guide.
- `experimental` keeps the original `chess_com_assignment_new` code layout and project history for comparison. Machine-local environment/GPU files and generated per-game prediction outputs are excluded from its public history.

## Model IDs

Read `M15L` as the large causal Transformer, the most recent 15 completed games and linear rating weighting. `M0L` is its no-history control. The number is history length, not parameter count.

| Part | Meaning | Options |
| --- | --- | --- |
| `M` | Large autoregressive Transformer | 153,731 parameters |
| `N` | Small autoregressive Transformer | 40,003 parameters |
| `T` | Large bidirectional encoder | 151,811 parameters |
| `P` | Small bidirectional encoder | 39,043 parameters |
| `15` | Completed games in history | `0`, `5`, `10`, `15` |
| `U` | Uniform training weights | Weight 1 |
| `L` | Linear training weights | Focal rating / 2000 |
| `E` | Exponential training weights | `2^((rating − 2000) / 500)` |
| `C` | Rating cutoff | Keep focal ratings ≥ 2300, with equal weights |

`B` is reserved for baselines:

| ID | Baseline | ID | Baseline |
| --- | --- | --- | --- |
| `B0a` | Higher-rated player wins; draw at equal ratings | `B4` | Random forest |
| `B0b` | Classic Elo expected score | `B5` | CatBoost |
| `B1` | Logistic regression on rating difference | `B6` | XGBoost |
| `B2` | Logistic regression on ratings and time control | `B7` | Multilayer perceptron |

Older runs use `B3` as an alias for `T0L`; it is counted once. The [M/N configs](train_transformer/M_N_model/configs/) and [T/P configs](train_transformer/T_P_model/configs/) define each Transformer run. Full score tables are in [RESULTS.md](RESULTS.md).

## Data and evaluation

I collected rated Standard Blitz games from the [Chess.com Published Data API](https://www.chess.com/news/view/published-data-api). Training uses January–October 2025 plus eligible games from existing 2024 pilot archives. All training targets had to finish before 1 November 2025 at 00:00 UTC.

| Evaluation set | Coverage | Games scored | Views |
| --- | --- | ---: | ---: |
| Official Titled Tuesday validation, Nov–Dec 2025 | 9 events | 7,204 | 8,462 |
| Titled Tuesday test snapshot, Jan–Dec 2026 | 49 events; partial snapshot | 94,352 | 173,524 |
| Ordinary rated 3+0, Nov–Dec 2025 | 500 players, 10 rating bands | 10,000 | 10,000 |

The full training pack and the 2025 evaluation targets have zero overlapping game IDs. The 2026 evaluation uses only the `test` split; `seen` and `review` rows are not scored. Each game has total weight one, whether it has one usable player view or two.

**Rating inputs:** training pairs the focal player's last rating from a completed game before the target starts with the opponent's rating after the target game (`mixed_rating_proxy_v1`). I use the opponent's post-game value as a practical estimate of their pre-game rating; I consider the resulting difference very small and negligible for this version.

To replace that estimate, I would need to query each opponent's archive and find their latest completed game before the target. At this scale, that means many extra serial PubAPI requests. With one weekend for the assignment, I couldn't fit that collection work in; I plan to add the opponent-history lookup in a future update. The target W/D/L value is masked from the input. Validation and test use both players' latest ratings from games completed before the target starts (`lagged_both_v1`), and target games remain in separate time splits. See the [rating policy](docs/rating_policy.md) for the source-time checks.

## What the results show

- On 2025 official TT, `T15L` led Log Loss at **0.798624**, improving on `T0L` by **0.002045**.
- On the 2026 TT snapshot, `B2` led at **0.792633**. The best encoder was `T5U` at 0.792792; the best causal model was `M5U` at 0.793381.
- On ordinary 3+0, `B2` led at **0.889908**. History raised Log Loss in 22 of 24 M/N comparisons; `T0L` to `T15L` increased it by 0.050699.

These results show that history can help on Titled Tuesday and hurt on ordinary 3+0. The comparisons use one seed. Since each history includes opponent strength as well as results, they do not isolate winning streaks as a cause.

Dataset composition may also matter. The ordinary sample has exactly 1,000 games in each rating band, while training follows the collected player/game mix. Transformers may be sensitive to that difference, but I did not have time to test it. A future experiment will fix the number of training examples per rating band; the current results do not establish that composition explains the loss gap.

See [RESULTS.md](RESULTS.md) for all leaderboards, rating-band analysis, history gains, architecture comparisons and figures.

## Data collection

The downloader keeps a persistent HTTP session, requests gzip responses and does not add fixed delays after successful responses. Requests stay serial across collector processes on one host, and all processes honor a shared `Retry-After` cooldown. Four local workers parse JSON, extract metadata, compress and write archives while the next serial HTTP request runs. Chess.com says serial access is unlimited and parallel requests may receive HTTP 429 responses; see its [PubAPI guidance](https://support.chess.com/en/articles/9650547-what-is-the-pubapi-and-how-do-i-use-it).

This is an independent project and is not affiliated with or endorsed by Chess.com.

Raw archives, SQLite indexes, packed datasets, checkpoints, logs and machine credentials stay outside Git. The collector keeps compact game metadata and the PGN start time; it discards moves, FEN and TCN before persisting the response.

## Repository layout

```text
configs/data/                 dataset and split definitions
data_processing/              collection, indexing, audit and packing
models/                       shared weighting definitions
stats_baseline/               fixed Elo and rating rules
train_transformer/T_P_model/  bidirectional encoder and per-model configs
train_transformer/M_N_model/  causal Transformer and per-model configs
train_baseline/               trainable classical and MLP baselines
evaluation/                   scoring, filters and report builders
scripts/                      dataset, training and evaluation workflows
tests/                        offline unit and integration tests
docs/                         data contracts and experiment protocols
assets/figures/               figures embedded in RESULTS.md
```

## Usage

The project targets Python 3.12. Create the `predictor` environment and install the requirements for the tasks you plan to run:

```bash
conda env create -f environment.yml
conda activate predictor
python -m pip install -r requirements.txt
python -m pip install -r requirements-evaluation.txt
python -m pip install -r requirements-train-transformer.txt
python -m pip install -r requirements-train-baseline.txt
```

Transformer training uses PyTorch 2.7.1. Install the CPU wheel for CPU-only work or the matching CUDA wheel for the host.

### Offline checks

```bash
python -m unittest discover -s tests -p 'test_*.py'
python -m tests.smoke
python -m evaluation.tt_post_eval --self-test
python -m train_transformer.M_N_model.ar3 self-test --device cpu
python -m evaluation.ar3_reports self-test
```

These checks use temporary fixtures and do not fetch data. On the approved GPU host, `scripts/verify_oom_backoff.sh` exercises the high-to-low CUDA batch probe on one idle allowlisted V100 and checks that the effective batch is preserved.

### Main workflows

- Build and audit the development/final-training packs: `scripts/workflows/run_dataset.sh`, `scripts/workflows/status_dataset.sh`, `scripts/workflows/verify_dataset.sh`.
- Train the four fixed seed-42 encoder weight modes: `scripts/workflows/run_full_v2.sh 42`.
- Run the encoder history-length ablation: `scripts/workflows/run_history_ablation.sh`.
- Train the M/N AR3 models: create a machine-local `configs/machine/ar3_v100_uuids.json` allowlist, then run `scripts/workflows/run_ar3_seed42.sh`. Each model has a JSON config under `train_transformer/M_N_model/configs/`. The runner starts from the configured high batch ceiling and halves on CUDA OOM while keeping the effective batch through gradient accumulation.
- Score the 2025 TT, 2026 TT test and ordinary 3+0 cohorts: `python -m evaluation.ar3_reports run --device cpu`.
- Train and score B4–B7: `scripts/workflows/run_baselines_seed42.sh`.
- Build the isolated 2026 TT dataset: `scripts/workflows/run_tt2026_dataset.sh`, `scripts/workflows/status_tt2026_dataset.sh`, `scripts/workflows/verify_tt2026_dataset.sh`.
- Rebuild the static result figures from the reviewed report CSVs: `python scripts/build_results_figures.py`.

The shell workflows expect their declared datasets and configurations to exist. See the matching files under `docs/` for exact paths and outputs.

The full evaluation command also expects trained checkpoints and the saved baseline probability inputs for each cohort. Those generated per-view artifacts are not bundled; the reviewed aggregate tables and figures are under `RESULTS.md` and `assets/figures/`.
