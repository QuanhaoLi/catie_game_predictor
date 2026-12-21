#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$project_root/scripts/activate_predictor.sh" "$project_root"
cd "$project_root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

seed="${1:-42}"
[[ "$seed" == "42" ]] || { echo "Per-model configs are fixed at seed 42" >&2; exit 1; }
gpu_lines="$(bash scripts/approved_v100s.sh)"
mapfile -t v100s <<<"$gpu_lines"
[[ "${#v100s[@]}" -eq 4 ]] || { echo "Expected four allowlisted V100s" >&2; exit 1; }
mkdir -p logs
codes=(U L E C)
pids=()
for slot in 0 1 2 3; do
  code="${codes[$slot]}"
  config="train_transformer/T_P_model/configs/P_15_${code}.json"
  gpu="${v100s[$slot]}"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" \
    python -u -m train_transformer.T_P_model.run_model "$config" --device cuda:0 --resume \
    >"logs/pilot500_40k_${seed}_${code}.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
