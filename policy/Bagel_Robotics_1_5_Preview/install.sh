#!/usr/bin/env bash
set -euo pipefail

# Usage: bash install.sh [env_dir]
# Install the Bagel-Robotics-1.5-Preview inference runtime and XPolicyLab into a dedicated environment.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUNTIME_ROOT="${SCRIPT_DIR}/runtime"

if [[ $# -gt 1 || "${1:-}" == -* ]]; then
    echo "Usage: bash install.sh [env_dir]" >&2
    exit 2
fi
ENV_DIR="${1:-${SCRIPT_DIR}/.venv}"

PYTHON_CMD="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_CMD}" ]]; then
    if command -v python3.10 >/dev/null 2>&1; then
        PYTHON_CMD="python3.10"
    else
        PYTHON_CMD="python3"
    fi
fi

"${PYTHON_CMD}" -m venv "${ENV_DIR}"
"${ENV_DIR}/bin/python" -m pip install --upgrade pip
TORCH_DEPS=(torch==2.11.0 torchvision==0.26.0)
"${ENV_DIR}/bin/python" -m pip install "${TORCH_DEPS[@]}" \
    --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"

"${ENV_DIR}/bin/python" -m pip install \
    -e "${RUNTIME_ROOT}[inference]" \
    -e "${XPL_ROOT}"
"${ENV_DIR}/bin/python" -m pip check
echo "Policy environment ready: ${ENV_DIR}"
