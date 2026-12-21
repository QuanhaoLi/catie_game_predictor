#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$project_root/miniconda3/etc/profile.d/conda.sh"
conda activate predictor
cd "$project_root"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -u -m train.history_ablation run --config configs/history_ablation_seed42.json
