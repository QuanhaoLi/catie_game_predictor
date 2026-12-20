#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$project_root/miniconda3/etc/profile.d/conda.sh"
conda activate predictor
cd "$project_root"
exec python -u -m data_processing.tt2026 resume --config configs/tt2026.json --run
