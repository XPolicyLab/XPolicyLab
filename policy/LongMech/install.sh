#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Mode 1: In-tree execution inside XPolicyLab/policy/LongMech (0 args or --in-place).
if [[ $# -eq 0 || "${1:-}" == "--in-place" ]]; then
    xpl_root="$(cd "$script_dir/../.." && pwd)"
    if [[ ! -f "$xpl_root/setup_policy_server.py" || ! -d "$xpl_root/policy" ]]; then
        echo 'Usage: install.sh [/path/to/XPolicyLab | --in-place]' >&2
        exit 2
    fi
    pkg_source="${LONGMECH_SRC_DIR:-git+https://github.com/LongShine-AI-Research/LongRua-Mech.git@freeze/freeze08-astra63-20261224}"
    python -m pip install -e "$xpl_root"
    python -m pip install "$pkg_source" numpy pillow pyyaml 'mcp>=1.9,<2' uvicorn
    exit 0
fi

# Mode 2: Source-checkout install copying the adapter into /path/to/XPolicyLab/policy/LongMech.
if [[ $# -ne 1 || ! -f "$1/setup_policy_server.py" || ! -d "$1/policy" ]]; then
    echo 'Usage: install.sh [/path/to/XPolicyLab | --in-place]' >&2
    exit 2
fi
repo="$(cd "$script_dir/../../.." && pwd)"
xpl_root="$(cd "$1" && pwd)"
destination="$xpl_root/policy/LongMech"

if [[ ! -f "$repo/pyproject.toml" ]]; then
    echo 'Run install.sh from the LongRua-Mech source checkout or inside XPolicyLab/policy/LongMech.' >&2
    exit 2
fi
if [[ -e "$destination" && ! "$destination" -ef "$script_dir" ]]; then
    echo "Policy destination already exists at $destination" >&2
    exit 2
fi
python -m pip install "$repo" numpy pillow pyyaml 'mcp>=1.9,<2' uvicorn
if [[ ! -e "$destination" ]]; then
    mkdir "$destination"
    cp "$script_dir/"{__init__.py,model.py,deploy.py,deploy*.yml,*.sh,.gitignore,README.md} "$destination/"
fi
