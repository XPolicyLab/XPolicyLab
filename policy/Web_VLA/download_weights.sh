#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEBVLA_ROOT="${WEBVLA_REPO_ROOT:-${SCRIPT_DIR}/source_webvla}"
if [[ ! -d "${WEBVLA_ROOT}/scripts" ]]; then
    WEBVLA_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
fi
if [[ ! -d "${WEBVLA_ROOT}/scripts" ]]; then
    WEBVLA_ROOT="$(python -c 'import os, starVLA; print(os.path.dirname(os.path.dirname(os.path.abspath(starVLA.__file__))))' 2>/dev/null || true)"
fi

TARGET="${1:-eval}"
python "${WEBVLA_ROOT}/scripts/download_weights.py"     --target "${TARGET}"     --output-dir "${SCRIPT_DIR}/checkpoints"
