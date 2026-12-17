#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl="$(cd "$here/../.." && pwd)"
source "$here/runtime.sh"
venv="${1:?Usage: bash install.sh /path/to/policy-venv}"

if [[ ! -e "$UNI_MAPX_ROOT" ]]; then
    mkdir -p "$(dirname "$UNI_MAPX_ROOT")"
    stage="$(mktemp -d "$UNI_MAPX_ROOT.tmp.XXXXXXXX")"
    trap 'if [[ -d "$stage" ]]; then rm -r -- "$stage"; fi' EXIT
    git init -q "$stage"
    git -C "$stage" fetch -q --depth=1 https://github.com/zhaolin-Sun-AI/Uni-MapX.git "$UNI_MAPX_REV"
    git -C "$stage" checkout -q --detach "$UNI_MAPX_REV"
    mv -T "$stage" "$UNI_MAPX_ROOT"
fi
check_uni_mapx_runtime

if [[ ! -e "$venv" ]]; then
    uv venv --python 3.11 "$venv"
fi
test -f "$venv/pyvenv.cfg" || { echo "Expected a dedicated virtual environment: $venv" >&2; exit 1; }
uv pip install --python "$venv/bin/python" -r "$xpl/pyproject.toml" -r "$here/requirements.txt"
PYTHONPATH="$UNI_MAPX_ROOT/policy:$(dirname "$xpl")" "$venv/bin/python" -c \
    'from XPolicyLab.policy.uni_mapx.model import Model'
echo "Uni-MapX runtime: $UNI_MAPX_ROOT"
