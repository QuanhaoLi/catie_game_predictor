#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mapfile -t allowed_uuids < <("$project_root/scripts/approved_v100s.sh")
[[ "${#allowed_uuids[@]}" -eq 4 ]] || { echo "Expected four approved V100 UUIDs" >&2; exit 1; }
python_bin="${CONDA_PREFIX:-$project_root/miniconda3/envs/predictor}/bin/python"
[[ -x "$python_bin" ]] || { echo "Predictor Python not found: $python_bin" >&2; exit 1; }
CUDA_VISIBLE_DEVICES="${allowed_uuids[0]}" "$python_bin" "$project_root/scripts/verify_oom_backoff.py" "$@"
