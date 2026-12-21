#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$project_root/scripts/activate_predictor.sh" "$project_root"
cd "$project_root"
exec python -u -m data_processing.titled_tuesday.tt2026 resume --config configs/data/tt2026.json --run
