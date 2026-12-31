#!/usr/bin/env bash
# Verify ARX-X5 assets and optionally download SAM3 weights with --sam3.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[TwinRUA] No trained action checkpoint required."
exec python3 "${SCRIPT_DIR}/tools/download_assets.py" --verify-x5 "$@"
