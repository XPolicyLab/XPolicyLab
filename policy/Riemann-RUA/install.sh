#!/bin/bash
set -euo pipefail

# Install official XPolicyLab and the vendored Riemann-RUA eval-only inference runtime
# (policy/Riemann-RUA/runtime) into the active policy Python environment.
#
# Usage:
#   cd <XPolicyLab>/policy/Riemann-RUA && bash install.sh
#
# Optional environment variables:
#   XPOLICYLAB_DIR       Local XPolicyLab checkout to install (auto-detected when inside XPolicyLab/policy/Riemann-RUA)
#   XPOLICYLAB_REPO_URL  Git URL for official XPolicyLab (default: git+https://github.com/XPolicyLab/XPolicyLab.git)
#   RIEMANN_RUA_EDITABLE      1 (default) for editable install (-e ./runtime[xpolicylab]), 0 for standard wheel install
#   INSTALL_VLLM=1       Also install vllm>=0.19.0 for local Riemann-RUA-27B serving

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT_TWO="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUNTIME_DIR="${SCRIPT_DIR}/runtime"

if [[ ! -f "${RUNTIME_DIR}/pyproject.toml" ]]; then
    echo "[Riemann-RUA] ERROR: Vendored runtime package not found at ${RUNTIME_DIR}/pyproject.toml" >&2
    exit 1
fi

_pip_install() {
    if python -m pip --version >/dev/null 2>&1; then
        python -m pip install "$@"
    elif command -v uv >/dev/null 2>&1; then
        uv pip install --python "$(command -v python)" "$@"
    else
        echo "[Riemann-RUA] ERROR: Neither 'python -m pip' nor 'uv' is available in the active environment." >&2
        exit 1
    fi
}

# 1) Install official XPolicyLab directly so ModelTemplate, client_server.ws,
#    and official XPolicyLab entrypoints are used without shims.
if [[ -n "${XPOLICYLAB_DIR:-}" && -f "${XPOLICYLAB_DIR}/pyproject.toml" ]]; then
    echo "[Riemann-RUA] Installing official XPolicyLab from ${XPOLICYLAB_DIR}"
    _pip_install -e "${XPOLICYLAB_DIR}"
elif [[ -f "${PARENT_TWO}/pyproject.toml" ]] && grep -q 'name = "xpolicylab"' "${PARENT_TWO}/pyproject.toml" 2>/dev/null; then
    echo "[Riemann-RUA] Installing official XPolicyLab from ${PARENT_TWO}"
    _pip_install -e "${PARENT_TWO}"
elif ! python -c "import client_server.ws" 2>/dev/null; then
    XPL_URL="${XPOLICYLAB_REPO_URL:-git+https://github.com/XPolicyLab/XPolicyLab.git}"
    echo "[Riemann-RUA] Installing official XPolicyLab from ${XPL_URL}"
    _pip_install "${XPL_URL}"
else
    echo "[Riemann-RUA] Official XPolicyLab is already installed in this environment."
fi

# 2) Install the self-contained Riemann-RUA eval-only runtime vendored under policy/Riemann-RUA/runtime.
if [[ "${RIEMANN_RUA_EDITABLE:-1}" == "1" ]]; then
    echo "[Riemann-RUA] Installing vendored Riemann-RUA runtime (editable) from ${RUNTIME_DIR}"
    _pip_install -e "${RUNTIME_DIR}[xpolicylab]"
else
    echo "[Riemann-RUA] Installing vendored Riemann-RUA runtime from ${RUNTIME_DIR}"
    _pip_install "${RUNTIME_DIR}[xpolicylab]"
fi

if [[ "${INSTALL_VLLM:-0}" == "1" ]]; then
    echo "[Riemann-RUA] Installing vLLM for local Riemann-RUA-27B serving..."
    _pip_install "vllm>=0.19.0"
elif ! python -c "import vllm" 2>/dev/null; then
    echo "[Riemann-RUA] Note: 'vllm' is not installed in this environment."
    echo "[Riemann-RUA] Install a CUDA-compatible vllm>=0.19 package for local Riemann-RUA-27B serving,"
    echo "[Riemann-RUA] or set RIEMANN_RUA_API_BASE / deploy.yml api_base to use an external vLLM server."
fi

echo "[Riemann-RUA] Installation complete."
