#!/bin/bash
# Install E5prit_RUA XPolicyLab adapter dependencies into the active Python environment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REAL_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ $# -ge 1 && -n "$1" ]]; then
    PYTHON_BIN="$1"
fi

"${PYTHON_BIN}" -m pip install -r "${SCRIPT_DIR}/requirements.txt"

if [[ -f "${REAL_DIR}/e5prit_rua/__init__.py" ]]; then
    E5PRIT_ROOT="${REAL_DIR}"
else
    E5PRIT_ROOT="$(cd "${REAL_DIR}/../.." && pwd)"
fi

if [[ -f "${E5PRIT_ROOT}/pyproject.toml" ]]; then
    "${PYTHON_BIN}" -m pip install -e "${E5PRIT_ROOT}" --no-deps
fi

CAD_FILE="${E5PRIT_ROOT}/e5prit_rua/core/ops/assets/wrist_finger_silhouettes.npz"
if [[ ! -f "${CAD_FILE}" ]]; then
    echo "[INSTALL][WARN] Missing bundled CAD silhouettes: ${CAD_FILE}" >&2
    exit 1
fi

if command -v codex >/dev/null 2>&1; then
    echo "[INSTALL] codex CLI found: $(command -v codex)"
else
    echo "[INSTALL][WARN] codex CLI not found in PATH; install Codex CLI or set E5PRIT_RUA_CODEX_BIN before EVAL_ENV_TYPE=sim." >&2
fi

echo "[INSTALL] E5prit_RUA ready (root=${E5PRIT_ROOT})"
