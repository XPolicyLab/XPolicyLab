#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

python -m pip install -e "${XPL_ROOT}"
if command -v codex >/dev/null; then
    codex --version
else
    echo "The machine of the evaluation client also needs the Codex CLI: npm install -g @openai/codex@0.178.0" >&2
fi
