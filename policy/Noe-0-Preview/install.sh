#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ "$(basename "$SCRIPT_DIR")" != "Noe-0-Preview" || ! -f "$XPL_ROOT/setup_policy_server.py" ]]; then
    echo "Place this adapter at XPolicyLab/policy/Noe-0-Preview before running this script." >&2
    exit 2
fi
python -m pip install -e "$XPL_ROOT"
python -m pip install -r "${SCRIPT_DIR}/requirements.txt"
