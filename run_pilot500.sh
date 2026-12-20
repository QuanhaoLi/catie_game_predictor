#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$project_root/miniconda3/etc/profile.d/conda.sh"
conda activate predictor
cd "$project_root"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

seed="${1:-42}"
base="runs/pilot500_40k_seed${seed}"
train="datasets/pilot500_40k/development/train/train.bin"
valid="datasets/pilot500_40k/development/validation/valid.bin"
[[ -s "$train" && -s "$valid" ]] || { echo "Pilot packs are missing" >&2; exit 1; }
mkdir -p logs
mkdir "$base"

modes=(uniform linear exp cut2300)
mapfile -t v100s < <(
    nvidia-smi --query-gpu=uuid,name --format=csv,noheader |
      awk -F, '$2 ~ /Tesla V100-PCIE-16GB/ {gsub(/[[:space:]]/, "", $1); print $1}'
)
[[ "${#v100s[@]}" -eq 4 ]] || { echo "Expected four Tesla V100 GPUs; refusing to train" >&2; exit 1; }
visible="$(IFS=,; echo "${v100s[*]}")"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$visible" \
  python -c 'import torch; names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]; print(names); assert len(names)==4 and all("V100" in n for n in names)'

pids=()
for slot in 0 1 2 3; do
    gpu="${v100s[$slot]}"
    mode="${modes[$slot]}"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" \
      python -u -m train.fit "$mode" "$train" "$base/$mode" \
        --valid "$valid" --seed "$seed" --device cuda:0 \
        --batch 512 --epochs 10 --model-size pilot_40k \
      > "logs/pilot500_40k_${seed}_${mode}.log" 2>&1 &
    pids+=("$!")
done

rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
done
if [[ "$rc" -eq 0 ]]; then
    for mode in "${modes[@]}"; do
        python -u -m test.score "$base/$mode/model.pt" "$valid" \
          "$base/$mode/validation_scores" --device cpu
    done
fi
exit "$rc"
