#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
xpl_root=$(cd "$script_dir/../.." && pwd)

# Use an activated CUDA-enabled environment for the model backend.
# The simulator installation belongs to RoboDojo's own setup script.
python -m pip install -r "$script_dir/requirements.txt"
python -m pip install -e "$xpl_root" --no-deps
