#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="https://github.com/SuhangXia/GW-HVLA-Preview.git"
REVISION="d305b5cfd83af123eaaa9d35e81a451afdd78751"
if [[ $# -eq 0 ]]; then
    src="$(cd "$HERE/../../../.." && pwd)/GW-HVLA-Preview"
    if [[ ! -d "$src" ]]; then
        git clone --no-checkout "$REPO" "$src"
        git -C "$src" checkout --detach "$REVISION"
    fi
    if [[ "$(git -C "$src" rev-parse HEAD)" != "$REVISION" ]]; then
        echo "Expected $REVISION in $src. To use an existing installation, pass its source directory." >&2
        exit 2
    fi
    bash "$src/install.sh"
elif [[ -d "$1" ]]; then
    python -m pip install "$1"
elif [[ "$1" =~ ^[a-f0-9]{40}$ ]]; then
    python -m pip install "git+${REPO}@$1"
else
    echo "Supply a local GW-HVLA-Preview checkout or its published full commit SHA" >&2
    exit 2
fi
python -m pip install -e "$HERE/../.."
