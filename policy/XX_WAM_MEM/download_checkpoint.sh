#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/paths.sh"
exec "${PYTHON_BIN:-python}" "$policy_dir/assets/download.py" "${1:-$asset_root}"
