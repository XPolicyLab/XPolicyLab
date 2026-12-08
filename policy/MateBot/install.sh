#!/usr/bin/env bash
set -euo pipefail

python_bin="${1:-python3}"
: "${OPENCC_SRC:?Set OPENCC_SRC to the source directory of your pinned OpenCC build}"
bun_bin="${MATEBOT_BUN:-bun}"
command -v "$bun_bin" >/dev/null
for tool in CodeRunTool ActionTool; do
    test -f "$OPENCC_SRC/tools/$tool/$tool.ts"
done
"$python_bin" -m pip install numpy pillow PyYAML scipy websockets
"$python_bin" -m pip check
