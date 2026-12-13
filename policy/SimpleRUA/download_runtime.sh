#!/usr/bin/env bash
# Install frozen SimpleRUA runtime code (HITSZ PHANES Lab); external model API access is supplied separately.
set -euo pipefail
if [[ $# -ne 1 ]]; then
    echo "usage: bash download_runtime.sh /path/to/environment/bin/python" >&2
    exit 2
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/install.sh" "$1" \
    'git+https://github.com/zhanxch/RUI.git@d13e9635688ab6af7e5d8986cf32bb4c4a14ad11'
