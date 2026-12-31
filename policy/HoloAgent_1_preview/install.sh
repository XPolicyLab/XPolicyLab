#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd -P)
python_bin=${AGENT_PYTHON:-python3.11}
"$python_bin" -c 'import sys
if sys.version_info[:2] != (3, 11):
    sys.exit("Set AGENT_PYTHON to a Python 3.11 interpreter")'
"$python_bin" -m pip install -r "$here/requirements.txt"
if [[ ! -f $here/../HWM0/model.py ]]; then
    echo 'Agent dependencies installed; run bash setup_hwm0.sh before evaluation.' >&2
else
    bash "$here/setup_hwm0.sh" --check
fi
