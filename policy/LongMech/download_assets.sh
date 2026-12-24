#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${LONGMECH_SAM3_URL:-}" ]]; then
    echo 'Using the configured SAM3 service.'
    exit 0
fi
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${SAM3_CHECKPOINT_PATH:-}" ]]; then
    test -r "$SAM3_CHECKPOINT_PATH"
    exit
fi
hf download facebook/sam3 sam3.pt --local-dir "$script_dir/checkpoints"
