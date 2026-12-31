#!/usr/bin/env bash
set -euo pipefail
export LOGIC_POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source_dir="$LOGIC_POLICY_DIR/model_code"
export PYTHONPATH="$source_dir/src${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${PYTHON_BIN:-python}
