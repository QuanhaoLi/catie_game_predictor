#!/usr/bin/env bash
set -euo pipefail

source "$HOME/game_predictor/miniconda3/etc/profile.d/conda.sh"
conda activate predictor
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

seed="${1:-42}"
base="runs/dev_${seed}"
mkdir -p logs
mkdir "$base"
modes=(uniform linear exp cut2300)
pids=()
mapfile -t gpus < <(
    nvidia-smi --query-gpu=uuid,name --format=csv,noheader |
      awk -F, '$2 ~ /Tesla V100-PCIE-16GB/ {gsub(/[[:space:]]/, "", $1); print $1}'
)
if [[ "${#gpus[@]}" -ne 4 ]]; then
    echo "Expected exactly four Tesla V100 GPUs; refusing to train" >&2
    exit 1
fi
visible="$(IFS=,; echo "${gpus[*]}")"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$visible" \
  python -c 'import torch; names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]; print(names); assert len(names)==4 and all("V100" in n for n in names)'

for slot in 0 1 2 3; do
    gpu="${gpus[$slot]}"
    mode="${modes[$slot]}"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" python -u -m train.fit "$mode" \
      packs/core/train.bin "$base/$mode" --valid packs/ttdev/valid.bin \
      --seed "$seed" --device cuda:0 --batch 1024 --epochs 20 \
      > "logs/dev_${seed}_${mode}.log" 2>&1 &
    pids+=("$!")
done

rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
done
exit "$rc"
