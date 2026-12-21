#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$project_root/miniconda3/etc/profile.d/conda.sh"
conda activate predictor
cd "$project_root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

data_root="${1:-datasets/tt2026_v1}"
out="${2:-reports/test_2026_models_seed42}"
allow_partial="${3:-}"
extra=()
if [[ "$allow_partial" == "partial" ]]; then extra+=(--allow-partial); fi
[[ ! -e "$out" ]] || { echo "Output exists; pass a new output path: $out" >&2; exit 1; }
mkdir -p "$out/predictions" "logs/test_2026_models_seed42"

python -m test.evaluate_2026_models self-test
python -m test.evaluate_2026_models inspect --data-root "$data_root" \
  --out "$out" --verify-files "${extra[@]}"

mapfile -t v100s < <(
    nvidia-smi --query-gpu=uuid,name --format=csv,noheader |
      awk -F, '$2 ~ /Tesla V100-PCIE-16GB/ {gsub(/[[:space:]]/, "", $1); print $1}'
)
[[ "${#v100s[@]}" -eq 4 ]] || { echo "Expected exactly four V100s" >&2; exit 1; }
running="$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader)"
[[ -z "${running//[[:space:]]/}" || "$running" == *"No running processes found"* ]] || {
    echo "GPU compute processes are active; refusing concurrent test inference" >&2
    echo "$running" >&2
    exit 1
}

gpu_groups=(
  "T15U T15L T15E T15C T10U T10L T10E T10C"
  "T5U T5L T5E T5C T0U T0L T0E T0C"
  "P15U P15L P15E P15C P10U P10L P10E P10C"
  "P5U P5L P5E P5C P0U P0L P0E P0C"
)
pids=()
for slot in 0 1 2 3; do
    read -r -a models <<< "${gpu_groups[$slot]}"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${v100s[$slot]}" \
      python -u -m test.evaluate_2026_models predict --data-root "$data_root" \
      --out "$out" --device cuda:0 --model-ids "${models[@]}" "${extra[@]}" \
      > "logs/test_2026_models_seed42/gpu_${slot}.log" 2>&1 &
    pids+=("$!")
done

python -u -m test.evaluate_2026_models predict --data-root "$data_root" --out "$out" \
  --device cpu --model-ids B0a B0b B1 B2 B4 B5 B6 B7 "${extra[@]}" \
  > logs/test_2026_models_seed42/cpu.log 2>&1 &
pids+=("$!")

rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
if [[ "$rc" -ne 0 ]]; then
    echo "Prediction worker failed; no aggregate leaderboard written" >&2
    exit "$rc"
fi
python -u -m test.evaluate_2026_models aggregate --data-root "$data_root" \
  --out "$out" "${extra[@]}"
