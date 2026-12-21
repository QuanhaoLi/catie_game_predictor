#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
machine_config="$project_root/configs/machine/ar3_v100_uuids.json"
[[ -s "$machine_config" ]] || { echo "Missing machine-local V100 UUID allowlist" >&2; exit 1; }
mapfile -t uuids < <(python -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["v100_uuids"]))' "$machine_config")
[[ "${#uuids[@]}" -eq 4 ]] || { echo "Expected four allowlisted V100 UUIDs" >&2; exit 1; }
[[ "$(printf '%s\n' "${uuids[@]}" | sort -u | wc -l | tr -d ' ')" -eq 4 ]] || { echo "Duplicate V100 UUID" >&2; exit 1; }
inventory="$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader)"
compute="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null || true)"
for uuid in "${uuids[@]}"; do
  row="$(printf '%s\n' "$inventory" | awk -F, -v id="$uuid" '{gsub(/[[:space:]]/, "", $1); if ($1==id) print $0}')"
  [[ "$row" == *"Tesla V100-PCIE-16GB"* ]] || { echo "Missing or non-V100 UUID: $uuid" >&2; exit 1; }
  if printf '%s\n' "$compute" | grep -Fqx "$uuid"; then
    echo "V100 is occupied: $uuid" >&2; exit 1
  fi
done
printf '%s\n' "${uuids[@]}"
