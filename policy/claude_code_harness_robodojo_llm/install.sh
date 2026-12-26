#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

python -m pip install -e "${XPL_ROOT}"
# The Python of the model's shell, with the packages of shell_requirements.txt and no others. It is the
# system's Python, because the shell can run that anyway.
/usr/bin/python3 -m venv --clear --without-pip "${SCRIPT_DIR}/.venv"
python -m pip --python "${SCRIPT_DIR}/.venv/bin/python" install -r "${SCRIPT_DIR}/shell_requirements.txt"
if command -v claude >/dev/null; then
    claude --version
else
    echo "The machine of the evaluation client also needs the Claude Code CLI: npm install -g @anthropic-ai/claude-code" >&2
fi
