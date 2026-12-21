# Full v2 development training

The verified full training packs are built on catadragon. Copy them to A before
launching this script:

- `datasets/blitz_wdl_v2/development/train/train.bin`
- `datasets/blitz_wdl_v2/development/validation_titled_tuesday/valid.bin`

`scripts/workflows/run_full_v2.sh` runs the existing 151,811-parameter model in the four fixed
weight modes (`uniform`, `linear`, `exp`, and `cut2300`) with seed 42, effective
batch 1,024, and up to 20 epochs. Each model reads its own
`train_transformer/T_P_model/configs/T_15_<mode>.json`. The CUDA runner probes a
large microbatch first, backs off on OOM, and uses gradient accumulation to
preserve the effective batch. It selects exactly four allowlisted Tesla V100s
and refuses missing or occupied cards; the GTX 750 is never selected.

The 2025 Titled Tuesday validation pack drives checkpoint selection. The script
scores those same validation samples after training. It does not load or score
the 2026 final test dataset. Final retraining can use
`datasets/blitz_wdl_v2/final_train/train.bin` after the development runs are
reviewed.

```bash
bash scripts/workflows/run_full_v2.sh 42
```
