#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

python -m pip install -e "${XPL_ROOT}"
if command -v claude >/dev/null; then
    claude --version
else
    echo "The machine of the evaluation client also needs the Claude Code CLI: npm install -g @anthropic-ai/claude-code" >&2
fi
