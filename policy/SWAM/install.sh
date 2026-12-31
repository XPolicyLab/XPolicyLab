#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN=${PYTHON_BIN:-python}
revision=7d5bc85ec086b9a7fc4bfe407b2c7e0ea1606dbc
source_root=${SWAM_ROOT:-"$SCRIPT_DIR/upstream/dreamzero"}
source_root=${source_root%/}
repo=$(dirname "$source_root")
if [[ -z ${SWAM_ROOT:-} && ! -e "$repo" ]]; then
    git clone --no-checkout https://github.com/shaaaaron/SWAM.git "$repo"
    git -C "$repo" checkout --detach "$revision"
fi
if [[ ! -d "$source_root/groot" || ! -f "$repo/examples/sft/train_vla_sft.py" ||
      "$(git -C "$repo" rev-parse HEAD)" != "$revision" ]] ||
      ! git -C "$repo" diff --quiet HEAD --; then
    echo "Expected a clean SWAM checkout at $revision (SWAM_ROOT=$source_root)." >&2
    exit 1
fi
echo "SWAM_ROOT=$source_root"
if [[ ${1:-} == --source-only ]]; then exit 0; fi
# Install adapter dependencies into an already configured SWAM or RoboTwin environment.
"$PYTHON_BIN" -m pip install -r "$SCRIPT_DIR/requirements.txt"
PYTHONPATH="$SCRIPT_DIR/../..:${PYTHONPATH:-}" "$PYTHON_BIN" -c 'from client_server.ws.model_server import PolicyServer; print("XPolicyLab websocket imports passed")'
