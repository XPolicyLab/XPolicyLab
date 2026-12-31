#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ "$1 $3 $4" == "RoboTwin aloha_agilex joint" ]]
# Deterministic CPU post-training. The standard GPU argument is unused.
export ROBOTWIN2_SRC="$(cd "$HERE/../../.." && pwd)"
dest="$HERE/checkpoints/$1-$2-$3-$4-$5"
python -m gw_hvla_preview.train "$HERE/data/$1-$2-$3-$4" "$dest"
python -m gw_hvla_preview.assets "$dest" --base-only
