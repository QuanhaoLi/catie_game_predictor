# Chess.com Blitz WDL predictor

Implementation of the experiment in `docs/Blitz_WDL_150K_v1.0.md`.
The source is split into the three project sections required by `docs/CODEX.md`:

- `data_processing/`: collection, indexing, validation, and sample packing
- `train/`: the shared model and four training modes
- `test/`: offline smoke test and checkpoint scoring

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
11.8 PyTorch wheel as specified in the experiment document. The four training
workers must use physical GPUs 1–4; physical GPU 0 is reserved and must not be
used. Keep the project and all its generated data under `~/game_predictor` on
the machine.
