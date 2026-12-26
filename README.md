# Chess.com Blitz WDL predictor — v2.0

Implementation of the full dataset plan in `docs/Blitz_WDL_150K_v2.0.md`.
The original `docs/Blitz_WDL_150K_v1.0.md` remains as design history and the
source for the unchanged 150K Transformer architecture and four weight modes.
The source is split into the three project sections required by `docs/CODEX.md`:

- `data_processing/`: collection, indexing, validation, and sample packing
- `train/`: the shared model and four training modes
- `test/`: offline smoke test and checkpoint scoring

The collector identifies itself as `BlitzWDL/1.0`. Set `CHESS_CONTACT` only
when a public project contact has been supplied.

The dataset pipeline uses `mixed_rating_proxy_v1` for training and
`lagged_both_v1` for validation and the 2026 Titled Tuesday final test.
Development training uses existing 2024 core data plus 2025 January–October;
final training uses existing 2024 core data plus all of 2025. Remaining and
expanded core accounts fetch only 2025. Training proxy ratings are audited
against available lagged candidate histories; this audit is not ground truth
for actual pre-game ratings.

## Dataset build controls

On the authorized machine, `run_dataset.sh` starts the resumable full build in
the background. Use `status_dataset.sh` to read live progress, `resume_dataset.sh`
after a paused collection, and `verify_dataset.sh` after packs are written.
The run builds datasets and quality reports only; it does not start formal GPU
training. Archive requests stay serial, use a persistent gzip-enabled HTTP
session, and do not add a delay after successful responses. The collector writes
only compact Standard Blitz metadata; remaining core accounts fetch 2025 only.
Existing 2024 pilot/shard data stays reusable as training history and targets.

## Local offline check

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m test.smoke
```

## GPU machine

Install Miniconda under `~/game_predictor/miniconda3`, create the `predictor`
environment with `CONDARC=.condarc conda env create -f environment.yml`, install the packages
from `requirements.txt` using the Tsinghua PyPI mirror, then install the CUDA
11.8 PyTorch wheel as specified in the experiment document. The four V100s are
selected by GPU UUID because CUDA ordinals differ from `nvidia-smi` indices on
this host. The GTX 750 (GPU 0) must not be used. Keep the project and generated
data under `~/game_predictor` on the machine.

After transferring verified full v2 development packs to A, use
`bash run_full_v2.sh 42` for the four fixed weight runs. See
`docs/full_v2_training.md` for input packs and validation behavior.

## Rating-band G series

`G500-1000` is the existing 40,003-parameter N15U checkpoint, registered under
the new rating-band series. Its legacy checkpoint remains at
`runs/rating_band_500_1000_seed42/N15U/model.pt`.

The other G models use the same 15-game causal AR3 inputs, with parameter count
scaled to keep about 30 training views per parameter. Training targets stop
before 1 November 2025; October 2025 is the validation holdout. The 2026
non-tournament casual Blitz files remain test sets and do not select checkpoints.
See [`docs/g_rating_bands.md`](docs/g_rating_bands.md) for the parameter table,
commands and registry.
The completed seed 42 runs and their October validation scores are in
[`reports/g_series_seed42/summary.md`](reports/g_series_seed42/summary.md).
All six G checkpoints were also evaluated on all six 2026 rating-band buckets;
the 36-pair result is in [`reports/g_series_2026_test_seed42/summary.md`](reports/g_series_2026_test_seed42/summary.md).
