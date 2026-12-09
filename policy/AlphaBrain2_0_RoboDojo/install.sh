#!/bin/bash
set -euo pipefail

ENV_NAME=${1:-alphabrain2}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
    set +u
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
        conda create -y -n "${ENV_NAME}" python=3.12
    fi
    conda activate "${ENV_NAME}"
    set -u
fi

python -m pip install --upgrade pip
python -m pip install -r "${SCRIPT_DIR}/requirements.txt"
if [[ -f "${XPL_ROOT}/pyproject.toml" || -f "${XPL_ROOT}/setup.py" ]]; then
    python -m pip install -e "${XPL_ROOT}" --no-deps
fi

echo "[INSTALL] AlphaBrain 2.0 environment ready: ${ENV_NAME}"
