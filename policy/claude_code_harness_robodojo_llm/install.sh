#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

python -m pip install -e "${XPL_ROOT}"
# The Python of the model's shell, with the packages of shell_requirements.txt and no others. By default it is
# the system's, because the shell can run that anyway. Only the machine of the evaluation client needs it.
if ! { "${SHELL_PYTHON:-/usr/bin/python3}" -m venv --clear --without-pip "${SCRIPT_DIR}/.venv" &&
    python -m pip --python "${SCRIPT_DIR}/.venv/bin/python" install --only-binary :all: \
        -r "${SCRIPT_DIR}/shell_requirements.txt"; }; then
    echo "The Python of the model's shell could not be set up, see above. The machine of the evaluation client" \
        "needs it unless shell is false. SHELL_PYTHON=/path/to/python3 names another Python, 3.10 to 3.12." >&2
fi
if command -v claude >/dev/null; then
    claude --version
else
    echo "The machine of the evaluation client also needs the Claude Code CLI: npm install -g @anthropic-ai/claude-code" >&2
fi
