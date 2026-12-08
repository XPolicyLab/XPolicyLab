#!/usr/bin/env bash
set -euo pipefail

python_bin="${1:-python3}"
command -v "${OPENCC_BIN:-opencc}" >/dev/null
"$python_bin" -m pip install numpy pillow PyYAML scipy websockets
"$python_bin" -m pip check
