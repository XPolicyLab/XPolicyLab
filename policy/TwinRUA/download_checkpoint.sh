#!/usr/bin/env bash
# TwinRUA has no trained action checkpoint; verify public ARX-X5 geometry assets instead.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[TwinRUA] No trained action checkpoint required (eval-only external-LLM agent)."
exec python3 "${SCRIPT_DIR}/tools/download_assets.py" --verify-x5 "$@"
