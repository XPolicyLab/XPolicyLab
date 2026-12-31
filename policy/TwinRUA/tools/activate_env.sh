#!/usr/bin/env bash
# Activate either an explicit virtualenv/conda prefix or a named conda environment.
set -euo pipefail

target_env="${1:-}"
if [[ -z "${target_env}" ]]; then
    echo "[TwinRUA] Missing Python environment argument" >&2
    exit 2
fi

if [[ -x "${target_env}/bin/python" ]]; then
    export VIRTUAL_ENV="${target_env}"
    export TWINRUA_ACTIVE_PREFIX="${target_env}"
    export PATH="${target_env}/bin:${PATH}"
    return 0 2>/dev/null || exit 0
fi

if ! command -v conda >/dev/null 2>&1; then
    for candidate in \
        "${HOME}/miniconda3/bin/conda" \
        "${HOME}/anaconda3/bin/conda" \
        "/opt/conda/bin/conda"; do
        if [[ -x "${candidate}" ]]; then
            export PATH="$(dirname "${candidate}"):${PATH}"
            break
        fi
    done
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "[TwinRUA] Neither prefix '${target_env}/bin/python' nor 'conda' found" >&2
    exit 2
fi

conda_base="$(conda info --base)"
# shellcheck disable=SC1091
source "${conda_base}/etc/profile.d/conda.sh"
conda activate "${target_env}"
export TWINRUA_ACTIVE_PREFIX="${CONDA_PREFIX}"
