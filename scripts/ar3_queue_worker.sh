#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/activate_predictor.sh" "$project_root"
cd "$project_root"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

slot="${1:?card slot required}"
gpu="${2:?V100 UUID required}"
case "$slot" in
  A) slot_index=0 ;;
  B) slot_index=1 ;;
  C) slot_index=2 ;;
  D) slot_index=3 ;;
  *) echo "unknown V100 slot: $slot" >&2; exit 2 ;;
esac

queue_config="$project_root/train_transformer/M_N_model/configs/queue_seed42.json"
[[ -s "$queue_config" ]] || { echo "Missing M/N queue config" >&2; exit 1; }
mapfile -t ids < <(python -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["queues_by_card"][sys.argv[2]]))' "$queue_config" "$slot")
[[ "${#ids[@]}" -gt 0 ]] || { echo "Empty queue for card $slot" >&2; exit 1; }

machine_config="$project_root/configs/machine/ar3_v100_uuids.json"
[[ -s "$machine_config" ]] || { echo "Missing machine-local UUID allowlist" >&2; exit 1; }
mapfile -t allowed < <(python -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["v100_uuids"]))' "$machine_config")
[[ "${#allowed[@]}" -eq 4 && "$gpu" == "${allowed[$slot_index]}" ]] || {
  echo "Queue slot $slot is not bound to its allowlisted V100 UUID" >&2; exit 1;
}
inventory="$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader)"
row="$(printf '%s\n' "$inventory" | awk -F, -v id="$gpu" '{gsub(/[[:space:]]/, "", $1); if ($1==id) print $0}')"
[[ "$row" == *"Tesla V100-PCIE-16GB"* ]] || { echo "UUID is absent or not an approved V100: $gpu" >&2; exit 1; }
compute_gpus="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null || true)"
if printf '%s\n' "$compute_gpus" | grep -Fqx "$gpu"; then
  echo "The assigned V100 already has a compute process: $gpu" >&2
  exit 1
fi

mkdir -p logs/ar3_seed42 runs/ar3_seed42
shift 2
if (($#)); then
  ids=("$@")
  mapfile -t configured_ids < <(python -c 'import json,sys; c=json.load(open(sys.argv[1])); print("\n".join(m for q in c["queues_by_card"].values() for m in q))' "$project_root/train_transformer/M_N_model/configs/queue_seed42.json")
  [[ "$(printf '%s\n' "${ids[@]}" | sort -u | wc -l | tr -d ' ')" -eq "${#ids[@]}" ]] || {
    echo "Duplicate model ID in custom queue" >&2; exit 1;
  }
  for model_id in "${ids[@]}"; do
    printf '%s\n' "${configured_ids[@]}" | grep -Fqx "$model_id" || {
      echo "Unknown model ID in custom queue: $model_id" >&2; exit 1;
    }
  done
  printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$slot" "$gpu ${ids[*]}" >>logs/ar3_seed42/reassignments.tsv
fi
for model_id in "${ids[@]}"; do
  echo "[$(date -u +%FT%TZ)] START $model_id on $gpu"
  if AR3_GPU_UUID="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" \
      python -u -m train_transformer.M_N_model.ar3 fit "$model_id" \
      --device cuda:0 --resume >>"logs/ar3_seed42/$model_id.log" 2>&1; then
    echo "[$(date -u +%FT%TZ)] COMPLETE $model_id on $gpu"
  else
    rc=$?
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$model_id" "$rc" >>logs/ar3_seed42/failures.tsv
    echo "[$(date -u +%FT%TZ)] FAILED $model_id rc=$rc; continuing queue" >&2
  fi
done
touch "runs/ar3_seed42/card_${slot}.queue_complete"
echo "[$(date -u +%FT%TZ)] CARD $slot QUEUE COMPLETE; keeping tmux window open"
exec sleep infinity
