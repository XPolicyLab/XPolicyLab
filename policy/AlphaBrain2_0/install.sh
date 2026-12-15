#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "[AlphaBrain2_0] Installing XPolicyLab (editable) and policy dependencies..."
pip install -e "${XPL_ROOT}"
pip install -r "${SCRIPT_DIR}/requirements.txt"
echo "[AlphaBrain2_0] Installation complete."
