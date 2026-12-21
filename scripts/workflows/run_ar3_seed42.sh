#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$project_root/scripts/activate_predictor.sh" "$project_root"
cd "$project_root"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

machine_config="$project_root/configs/machine/ar3_v100_uuids.json"
[[ -s "$machine_config" ]] || { echo "Missing machine-local V100 UUID allowlist: $machine_config" >&2; exit 1; }
mapfile -t gpus < <(python -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["v100_uuids"]))' "$machine_config")
[[ "${#gpus[@]}" -eq 4 ]] || { echo "Expected exactly four configured V100 UUIDs" >&2; exit 1; }
[[ "$(printf '%s\n' "${gpus[@]}" | sort -u | wc -l | tr -d ' ')" -eq 4 ]] || { echo "Duplicate UUID in allowlist" >&2; exit 1; }

gpu_inventory="$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader)"
for gpu in "${gpus[@]}"; do
  row="$(printf '%s\n' "$gpu_inventory" | awk -F, -v id="$gpu" '{gsub(/[[:space:]]/, "", $1); if ($1==id) print $0}')"
  [[ "$row" == *"Tesla V100-PCIE-16GB"* ]] || { echo "Configured UUID is absent or is not a V100: $gpu ($row)" >&2; exit 1; }
done
compute_gpus="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null || true)"
for gpu in "${gpus[@]}"; do
  if printf '%s\n' "$compute_gpus" | grep -Fqx "$gpu"; then
    echo "V100 already has a compute process: $gpu" >&2
    exit 1
  fi
done

session="ar3_seed42"
if tmux has-session -t "$session" 2>/dev/null; then
  echo "tmux session $session already exists; refusing to duplicate queues" >&2
  exit 1
fi
python -m train_transformer.M_N_model.ar3 prepare >runs/ar3_seed42_prepare.json
python -m train_transformer.M_N_model.ar3 self-test
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${gpus[0]}" \
  python -m train_transformer.M_N_model.ar3 self-test --device cuda:0

mkdir -p logs/ar3_seed42 runs/ar3_seed42 reports/ar3_seed42
python - "$machine_config" <<'PY' >runs/ar3_seed42/launch.json
import json,sys
from datetime import datetime,timezone
from pathlib import Path
cfg=json.loads(Path(sys.argv[1]).read_text())
print(json.dumps({"started_utc":datetime.now(timezone.utc).isoformat(),
  "experiment":"AR3 seed 42","session":"ar3_seed42",
  "v100_uuids":cfg["v100_uuids"],"excluded_uuids":cfg["excluded_uuids"]},indent=2))
PY

tmux new-session -d -s "$session" -n V100-A "bash '$project_root/scripts/ar3_queue_worker.sh' A '${gpus[0]}'"
tmux new-window -d -t "$session" -n V100-B "bash '$project_root/scripts/ar3_queue_worker.sh' B '${gpus[1]}'"
tmux new-window -d -t "$session" -n V100-C "bash '$project_root/scripts/ar3_queue_worker.sh' C '${gpus[2]}'"
tmux new-window -d -t "$session" -n V100-D "bash '$project_root/scripts/ar3_queue_worker.sh' D '${gpus[3]}'"
tmux select-window -t "$session:V100-A"
echo "Started tmux session $session with four UUID-isolated queues."
cat runs/ar3_seed42/launch.json
