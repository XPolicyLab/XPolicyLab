#!/bin/bash
set -euo pipefail

weights_dir=${1:?Usage: bash download_weights.sh WEIGHTS_DIR DEPTH_REVISION}
depth_revision=${2:?Supply the Depth Anything V2 snapshot SHA from the evaluation record.}
if [[ ! "$depth_revision" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Expected a 40-character Depth Anything V2 revision SHA." >&2
    exit 2
fi

hf download facebook/sam3 --revision 3c879f39826c281e95690f02c7821c4de09afae7 \
    --local-dir "$weights_dir/sam3"
hf download depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf --revision "$depth_revision" \
    --local-dir "$weights_dir/depth_anything_v2_metric_indoor_large"
