# Full v2 development training

The verified full training packs are built on catadragon. Copy them to A before
launching this script:

- `datasets/blitz_wdl_v2/development/train/train.bin`
- `datasets/blitz_wdl_v2/development/validation_titled_tuesday/valid.bin`

`run_full_v2.sh` runs the existing 151,811-parameter model in the four fixed
weight modes (`uniform`, `linear`, `exp`, and `cut2300`) with seed 42, batch
1024, and up to 20 epochs. It selects exactly four Tesla V100s by UUID and
refuses to train if it cannot find all four. The GTX 750 is never selected.

The 2025 Titled Tuesday validation pack drives checkpoint selection. The script
scores those same validation samples after training. It does not load or score
the 2026 final test dataset. Final retraining can use
`datasets/blitz_wdl_v2/final_train/train.bin` after the development runs are
reviewed.

```bash
bash run_full_v2.sh 42
```
