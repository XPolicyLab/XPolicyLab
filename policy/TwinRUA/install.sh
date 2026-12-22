#!/usr/bin/env bash
# Install the XPolicyLab server and TwinRUA planner into the active Python environment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TWIN_RUA_SRC="${TWIN_RUA_SRC:-${SCRIPT_DIR}/runtime}"

if [[ ! -f "${TWIN_RUA_SRC}/pyproject.toml" ]]; then
    echo "[TwinRUA] Missing runtime project: ${TWIN_RUA_SRC}/pyproject.toml" >&2
    exit 1
fi

# Ensure official PyPI is available as fallback when a regional mirror omits openai-codex.
if [[ "${PIP_EXTRA_INDEX_URL:-}" != *"pypi.org/simple"* ]]; then
    export PIP_EXTRA_INDEX_URL="${PIP_EXTRA_INDEX_URL:+${PIP_EXTRA_INDEX_URL} }https://pypi.org/simple"
fi
python -m pip install --upgrade pip "packaging>=24.2" "setuptools>=77.0.3"
python -m pip install -e "${XPL_ROOT}"
python -m pip install -e "${TWIN_RUA_SRC}[xpolicylab,twin,robodojo,benchmarks]" "python-fcl>=0.7,<0.8"
python -c "import twin_rua; print(twin_rua.__file__)"
