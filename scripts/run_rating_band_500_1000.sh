#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
conda_root="$project_root/miniconda3"
[[ -f "$conda_root/etc/profile.d/conda.sh" ]] || { echo "Project Conda installation is missing" >&2; exit 1; }
source "$conda_root/etc/profile.d/conda.sh"
conda activate predictor
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$project_root"

machine_config="$project_root/configs/machine/ar3_v100_uuids.json"
[[ -s "$machine_config" ]] || { echo "Missing machine-local V100 UUID allowlist" >&2; exit 1; }
mapfile -t allowed_uuids < <(python -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["v100_uuids"]))' "$machine_config")
[[ "${#allowed_uuids[@]}" -eq 4 ]] || { echo "Expected four allowlisted V100 UUIDs" >&2; exit 1; }
uuid="${allowed_uuids[0]}"
inventory="$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader)"
row="$(printf '%s\n' "$inventory" | awk -F, -v id="$uuid" '{gsub(/[[:space:]]/, "", $1); if ($1==id) print $0}')"
[[ "$row" == *"Tesla V100-PCIE-16GB"* ]] || { echo "First approved UUID is not an installed V100" >&2; exit 1; }
compute="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null || true)"
if printf '%s\n' "$compute" | grep -Fqx "$uuid"; then
  echo "First approved V100 is occupied" >&2
  exit 1
fi

source_pack="$project_root/datasets/blitz_wdl_v2/development/train/train.bin"
rating_pack="$project_root/datasets/experiments/rating_band_500_1000_seed42"
python -m data_processing.rating_band "$source_pack" --out "$rating_pack"
CUDA_VISIBLE_DEVICES="$uuid" AR3_GPU_UUID="$uuid" \
  python -m train.rating_band_ar3 --config configs/experiments/rating_band_500_1000_seed42.json --device cuda:0
