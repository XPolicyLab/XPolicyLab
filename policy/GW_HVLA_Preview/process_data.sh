#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ "$1 $3 $4" == "RoboTwin aloha_agilex joint" && "${5:-50}" == 50 ]]
python -m gw_hvla_preview.prepare "$HERE/data/$1-$2-$3-$4"
