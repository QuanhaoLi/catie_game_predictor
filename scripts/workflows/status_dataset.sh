#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$project_root/scripts/activate_predictor.sh" "$project_root"
cd "$project_root"
python -m data_processing.development.pipeline status --config configs/data/development_v2.json \
  --shard remaining_4358_remote
if [[ -f logs/dataset-v2.pid ]]; then
    pid="$(cat logs/dataset-v2.pid)"
    if kill -0 "$pid" 2>/dev/null; then
        echo "pipeline_pid=$pid running"
    else
        echo "pipeline_pid=$pid not-running"
    fi
fi
tail -n 12 logs/dataset-v2.log 2>/dev/null || true
