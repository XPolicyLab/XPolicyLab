#!/usr/bin/env bash
# Install frozen SimpleRUA runtime code (HITSZ PHANES Lab); external model API or Codex broker access is supplied separately.
set -euo pipefail
if [[ $# -ne 1 ]]; then
    echo "usage: bash download_runtime.sh /path/to/environment/bin/python" >&2
    exit 2
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/install.sh" "$1" \
    'git+https://github.com/zhanxch/SimpleRUA.git@1e2d8e23ceb468b56c83f15aedd65ffa3fbb27dd'
