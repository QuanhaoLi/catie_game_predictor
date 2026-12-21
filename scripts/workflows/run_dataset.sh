#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$project_root/scripts/activate_predictor.sh" "$project_root"
cd "$project_root"
mkdir -p logs
pidfile="logs/dataset-v2.pid"
logfile="logs/dataset-v2.log"

if [[ -f "$pidfile" ]]; then
    oldpid="$(cat "$pidfile")"
    if kill -0 "$oldpid" 2>/dev/null; then
        echo "Dataset pipeline already running: PID $oldpid"
        exit 2
    fi
fi

nohup python -u -m data_processing.development.pipeline all \
  --config configs/data/development_v2.json --shard remaining_4358_remote \
  > "$logfile" 2>&1 < /dev/null &
pid="$!"
printf '%s\n' "$pid" > "$pidfile"
sleep 1
if kill -0 "$pid" 2>/dev/null; then
    echo "Started dataset-v2 pipeline PID=$pid log=$logfile"
else
    echo "Dataset pipeline exited during startup; see $logfile" >&2
    exit 1
fi
