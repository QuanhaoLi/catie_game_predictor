# 500-account pilot training

This isolated pilot checks the v2 sequence pipeline and rating-weight experiments
before the full cohort is ready. It keeps the production input, labels, splits,
rating proxies, and four weight modes. The formal 151,811-parameter model remains
the default in `train.fit`.

The smaller `pilot_40k` model uses width 32, four heads, three pre-norm encoder
layers, and feed-forward width 128. It keeps the 16-token, 7-feature input and
three-class W/D/L output and has 39,043 parameters. The pilot training pack uses
existing 2024 games plus 2025 January–October; validation uses 2025 November–
December. Final training data is also packed from existing 2024 and all of 2025.

On A, the source index must first be the verified 500-account
`indexes/pilot-500-v2.sqlite`. The pilot builder copies it to an isolated working
index, checks SQLite integrity, then builds:

- `datasets/pilot500_40k/development/train/train.bin`
- `datasets/pilot500_40k/development/validation/valid.bin`
- `datasets/pilot500_40k/final_train/train.bin`

Run the four modes on the four Tesla V100s with:

```bash
python -m data_processing.pilot500 --config configs/pilot_500.json
bash run_pilot500.sh 42
```

The script selects V100s by UUID and refuses to use the GTX 750. The 2025
November–December pilot validation is small, so treat these results as a pipeline
and learning-curve check. Keep 2026 Titled Tuesday untouched for final evaluation.
