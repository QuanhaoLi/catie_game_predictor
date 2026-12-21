#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$project_root/scripts/activate_predictor.sh" "$project_root"
cd "$project_root"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -u -m train_transformer.T_P_model.history_ablation run --config train_transformer/T_P_model/configs/history_ablation_seed42.json
