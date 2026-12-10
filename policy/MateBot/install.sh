#!/usr/bin/env bash
set -euo pipefail

python_bin="${1:-python3}"
if [[ "${MATEBOT_TOOL_BACKEND:-}" == "opencc" || ( -z "${MATEBOT_TOOL_BACKEND:-}" && -n "${OPENCC_BIN:-}" ) ]]; then
    command -v "${OPENCC_BIN:-opencc}" >/dev/null
fi
"$python_bin" -m pip install numpy pillow PyYAML scipy websockets
"$python_bin" -m pip check
