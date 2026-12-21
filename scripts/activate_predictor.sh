#!/usr/bin/env bash
# Source this helper with the project root as the first argument.
project_root="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "predictor" || -n "${VIRTUAL_ENV:-}" ]]; then
    return 0
fi

if [[ -f "$project_root/miniconda3/etc/profile.d/conda.sh" ]]; then
    source "$project_root/miniconda3/etc/profile.d/conda.sh"
elif [[ -n "${CONDA_EXE:-}" ]]; then
    conda_base="$("$CONDA_EXE" info --base)"
    source "$conda_base/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    echo "Activate a Python environment or install Conda before running this workflow." >&2
    return 1
fi

conda activate predictor
