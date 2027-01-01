#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON="python"
if [[ -x "${SCRIPT_DIR}/.venv/bin/python" ]]; then
    DEFAULT_PYTHON="${SCRIPT_DIR}/.venv/bin/python"
fi
exec "${PYTHON_BIN:-${DEFAULT_PYTHON}}" "${SCRIPT_DIR}/download_checkpoint.py" "$@"
