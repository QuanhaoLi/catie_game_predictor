#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/scripts/activate_predictor.sh" "$project_root"
cd "$project_root"
python -m train_transformer.M_N_model.ar3 status
if tmux has-session -t ar3_seed42 2>/dev/null; then
  tmux list-windows -t ar3_seed42 -F '#{window_name}: #{pane_current_command}'
else
  echo "tmux session ar3_seed42 is not present"
fi
nvidia-smi --query-gpu=uuid,name,utilization.gpu,memory.used --format=csv,noheader
