# History-length ablation · seed 42

Run the 24 new history-length models with:

```bash
bash scripts/workflows/run_history_ablation.sh
```

The scheduler reuses the T and P training packs and the original validation
pack for checkpoint selection. T uses the 5,078,912-view full development pack
and 7,724-game/8,993-view TT validation. P uses the 820,707-view 500-account
development pack and its 127-game/187-view selection validation. Every model is
then scored on the same full 2025 TT validation pack. No 2026 TT path is used.

`history_length` selects the last `history_length` historical tokens plus the
current-game token from the original 16-token input. The retained positions
keep their original positional embeddings. At zero history only token 16 is
fed through the Transformer. The pack, rows, labels, normalization, model
parameters, weight function, optimizer, batch size, epoch cap, validation
frequency, and early stopping remain series-specific and otherwise unchanged.

Each card runs its configured queue sequentially on one V100 selected by UUID.
New model runs are written to `runs/ablation_seed42/<model_id>/`, with one
`logs/ablation_seed42/<model_id>.log` per run. `latest.pt` saves model,
optimizer, sampler, and random states at validation checkpoints; restart the
same command to resume. Completed matching runs are skipped. Failed items are
recorded under `ablation-status.json` and the card continues to its next item.

The eight 15-game checkpoints are registered under T15/P15 IDs while their
legacy checkpoint paths remain unchanged. `reports/ablation_seed42/` contains
`model_registry.csv`, input fingerprints, `metrics.csv`, `summary.md`, and the
run result record. Log Loss, Brier, accuracy, Macro F1, draw recall, and dual-
view average TV use the same 7,724 games/8,993 views. History gain is
`LL(0) - LL(h)` for each series and weight mode.

The prior `B3` name is recorded as the legacy alias for `T0L`; B0a, B0b, B1,
and B2 keep their existing names.

Before launching, the scheduler checks pack counts, verifies the 15-game
checkpoints against their saved full-validation predictions, and requires four
idle Tesla V100s. It refuses to use the GTX 750 or run while another compute
process occupies a V100.
