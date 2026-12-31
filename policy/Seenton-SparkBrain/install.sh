#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python -m pip install -e "$script_dir/../.." -r "$script_dir/requirements-runtime.txt" \
    -r "$script_dir/requirements-agent.txt"
