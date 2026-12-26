#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

python -m pip install -e "${XPL_ROOT}"
# The Python of the model's shell, with the packages of shell_requirements.txt and no others. It is the
# system's Python, because the shell can run that anyway.
/usr/bin/python3 -m venv --clear --without-pip "${SCRIPT_DIR}/.venv"
python -m pip --python "${SCRIPT_DIR}/.venv/bin/python" install -r "${SCRIPT_DIR}/shell_requirements.txt"
if command -v codex >/dev/null; then
    codex --version
else
    echo "The machine of the evaluation client also needs the Codex CLI: npm install -g @openai/codex@0.178.0" >&2
fi
