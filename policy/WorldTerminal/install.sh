#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
python -m pip install -e "${XPL_ROOT}"
python -m pip install "https://github.com/org2AI/worldterminal-sdk/releases/download/v0.1.0/worldterminal_sdk-0.1.0-py3-none-any.whl#sha256=36226fe20a8a294ffacf682a67cae8d9b72d5fe020f5da95ca61d8b9c526736d"
python -c 'from worldterminal_sdk import Client; print("WorldTerminal SDK ready")'
