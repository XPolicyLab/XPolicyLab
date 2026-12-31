#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-legacy}" in
    native)
        exec python -m pip install -e "${script_dir}/../.." -e "${script_dir}/sft"
        ;;
    legacy) ;;
    *) echo "Usage: $0 [native|legacy]" >&2; exit 2 ;;
esac
source_dir="${MOTUBRAIN_SOURCE_ROOT:-${script_dir}/source}"
if [[ ! -f "${source_dir}/pyproject.toml" ]]; then
    echo "Set MOTUBRAIN_SOURCE_ROOT to the standalone MotuBrain2.0-Robodojo-eval checkout." >&2
    exit 2
fi
# Install into the active dedicated policy environment. Never modifies the simulator env.
python -m pip install -e "${source_dir}"
