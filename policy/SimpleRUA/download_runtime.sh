#!/usr/bin/env bash
# Install frozen SimpleRUA runtime code (HITSZ PHANES Lab); Codex CLI and credentials are configured separately.
set -euo pipefail
if [[ $# -ne 1 ]]; then
    echo "usage: bash download_runtime.sh /path/to/environment/bin/python" >&2
    exit 2
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/install.sh" "$1" \
    'git+https://github.com/zhanxch/SimpleRUA.git@51c7c3e145945f03ed708723ba393a7aaa18cb22'
