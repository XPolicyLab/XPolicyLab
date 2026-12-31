#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python -m gw_hvla_preview.assets "$HERE/checkpoints/gw-hvla-v11" "$@"
