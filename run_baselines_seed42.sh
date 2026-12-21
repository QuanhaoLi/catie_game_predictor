#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$project_root/miniconda3/etc/profile.d/conda.sh"
conda activate predictor
cd "$project_root"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p logs/baselines_seed42

python -u -m train.baseline_data prepare > logs/baselines_seed42/prepare.log 2>&1

mapfile -t v100s < <(
    nvidia-smi --query-gpu=uuid,name --format=csv,noheader |
      awk -F, '$2 ~ /Tesla V100-PCIE-16GB/ {gsub(/[[:space:]]/, "", $1); print $1}'
)
[[ "${#v100s[@]}" -eq 4 ]] || { echo "Expected exactly four Tesla V100 GPUs" >&2; exit 1; }
running="$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader)"
[[ -z "${running//[[:space:]]/}" || "$running" == *"No running processes found"* ]] || {
    echo "GPU compute processes are already running; refusing baseline start" >&2
    echo "$running" >&2
    exit 1
}
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${v100s[0]}" \
  python -u -m train.baseline_models self-test --device cuda:0 \
  > logs/baselines_seed42/self-test.log 2>&1

pids=()
names=(B4 B5 B6 B7)
python -u -m train.baseline_models fit B4 --device cpu \
  > logs/baselines_seed42/B4.log 2>&1 &
pids+=("$!")
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${v100s[0]}" \
  python -u -m train.baseline_models fit B5 --device cuda:0 \
  > logs/baselines_seed42/B5.log 2>&1 &
pids+=("$!")
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${v100s[1]}" \
  python -u -m train.baseline_models fit B6 --device cuda:0 \
  > logs/baselines_seed42/B6.log 2>&1 &
pids+=("$!")
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${v100s[2]}" \
  python -u -m train.baseline_models fit B7 --device cuda:0 \
  > logs/baselines_seed42/B7.log 2>&1 &
pids+=("$!")

rc=0
for i in 0 1 2 3; do
    if wait "${pids[$i]}"; then
        echo "COMPLETE ${names[$i]}"
    else
        echo "FAILED ${names[$i]}" >&2
        rc=1
    fi
done

if python -u -m train.leaderboard > logs/baselines_seed42/leaderboard.log 2>&1; then
    echo "LEADERBOARD_COMPLETE"
else
    echo "LEADERBOARD_INCOMPLETE; see logs/baselines_seed42/leaderboard.log" >&2
    rc=1
fi
exit "$rc"
