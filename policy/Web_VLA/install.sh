#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEBVLA_ROOT="${WEBVLA_REPO_ROOT:-${SCRIPT_DIR}/source_webvla}"
if [[ ! -d "${WEBVLA_ROOT}/starVLA" || ! -d "${WEBVLA_ROOT}/web_vla" ]]; then
    CAND_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
    if [[ -d "${CAND_ROOT}/starVLA" && -d "${CAND_ROOT}/web_vla" ]]; then
        WEBVLA_ROOT="${CAND_ROOT}"
    else
        WEBVLA_ROOT="${SCRIPT_DIR}/source_webvla"
        if [[ ! -d "${WEBVLA_ROOT}/.git" ]]; then
            git clone https://github.com/fffstrong/webvla-robotwin.git "${WEBVLA_ROOT}"
        fi
    fi
fi

if [[ $# -ge 1 && -x "$1" ]]; then
    PY="$1"
else
    ENV_NAME="${1:-web-vla}"
    if command -v conda >/dev/null 2>&1; then
        source "$(conda info --base)/etc/profile.d/conda.sh"
        if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
            conda create -y -n "${ENV_NAME}" python=3.10 ffmpeg -c conda-forge
        fi
        conda activate "${ENV_NAME}"
    fi
    PY="python"
fi

"${PY}" -m pip install --upgrade pip
if ! "${PY}" -c "import torch" >/dev/null 2>&1; then
    "${PY}" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
fi
"${PY}" -m pip install -r "${WEBVLA_ROOT}/requirements.txt"
"${PY}" -m pip install -e "${WEBVLA_ROOT}" --no-deps
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -f "${XPL_ROOT}/pyproject.toml" ]]; then
    "${PY}" -m pip install -e "${XPL_ROOT}"
fi
echo "[install] Web-VLA environment installed successfully."
