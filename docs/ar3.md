# AR3 seed-42 workflow

AR3 is a separate decoder-only Transformer experiment over the existing packed data. It does not load or overwrite legacy checkpoints.

## Model IDs

The new IDs are `{series}{history}{weight}`. `M` uses the former full `T` training package and `N` uses the former pilot `P` package. `B` is reserved for baseline IDs. The history length is one of `15`, `10`, `5`, or `0`; `U/L/E/C` mean uniform, linear, exponential, and cut2300 training weights. The mapping from the old family names is retained in each model's metadata and the final model registry.

## Inputs and architecture

All models reuse the existing series-specific train and development-validation binaries. `M` uses 5,078,912 training views and 7,724 games/8,993 views for checkpoint selection. `N` uses 820,707 training views and 127 games/187 views for checkpoint selection.

Each history game becomes three ordered tokens: rating difference, mean rating, and the player's W/D/L result. The target game contributes only its rating-difference and mean-rating tokens. Time controls, color, account ID, event ID, timestamps, and target results do not enter AR3. The attention mask is causal.

The existing training binaries retain `mixed_rating_proxy_v1`; the opponent post-game rating in that proxy may be label-related. Validation and test packages keep their existing `lagged_both_v1` ratings. AR3 does not rebuild the rating data.

## Run and resume

Every M/N ID has one file in `train_transformer/M_N_model/configs/`, named like `M_15_L.json`. The card queue is separate at `queue_seed42.json`. Create the machine-local UUID allowlist at `configs/machine/ar3_v100_uuids.json`; it is git-ignored by design. The allowlist must name the four approved V100 devices; the launcher refuses missing devices or occupied cards and never falls back to another GPU.

```bash
./scripts/workflows/run_ar3_seed42.sh
./scripts/status_ar3_seed42.sh
```

The launcher runs CPU and CUDA self-tests, verifies the existing packed data, and starts four persistent tmux card queues. The training script probes from the configured large microbatch ceiling, catches CUDA OOM, and halves the microbatch until it fits. Gradient accumulation preserves each model's configured effective batch. The selected microbatch, accumulation count, and OOM retry count are recorded. Each model has its own log, configuration snapshot, best checkpoint, and resumable `latest.pt` under `runs/ar3_seed42/<ID>/`.

While training continues, completed checkpoints may be precomputed on CPU without opening labels or calculating scores:

```bash
python -m evaluation.ar3_reports precompute --device cpu --threads 4
```

This writes only key-aligned probabilities under `runs/ar3_seed42/precomputed/`. The full score tables remain gated on all 32 checkpoints being complete.

## Score the frozen checkpoints

Run evaluation after all 32 models have `training_complete.json` and matching selection summaries:

```bash
CUDA_VISIBLE_DEVICES=<approved-v100-uuid> \
  python -m evaluation.ar3_reports run --device cuda:0
```

The evaluator keeps these cohorts separate:

- Nine official 2025 Titled Tuesday events: 7,204 games and 8,462 views, plus the eight existing B baselines.
- The frozen 49-event 2026 Titled Tuesday `test` split: 94,352 games and 173,524 views, with `seen` and `review` excluded.
- The 2025 regular Blitz 3+0 sample: 10,000 games from 500 accounts, with the original ten rating bands.

It writes per-view probabilities, `leaderboard.csv`, `leaderboard.md`, `history_gain.csv`, and a unified `model_registry.csv` under `reports/ar3_seed42/`. Where old T/P predictions exist on the same 2025 target keys, `legacy_comparison.csv` compares them with the matching M/N models. The old and AR3 models differ in time-control inputs, token encoding, and attention structure together; their differences do not isolate a single change.
