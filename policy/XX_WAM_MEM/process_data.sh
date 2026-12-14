#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/paths.sh"
if [[ $# -lt 4 || $1 != RoboDojo || $3 != arx_x5 || $4 != ee ]]; then
    echo "Usage: $0 RoboDojo s020000 arx_x5 ee [--device cuda:0]" >&2
    exit 2
fi
shift 4
cd "$source_root"
export PYTHONPATH="$source_root/src${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON_BIN:-python}"
wan="${XX_WAM_MEM_WAN_ROOT:-$asset_root/weights/checkpoints/Wan2.1-I2V-14B-480P}"
joint="${EFFECTWAM_JOINT_DATA:-data/robodojo_joint_xx_open}"
"$python_bin" -m xx_wam_mem.cli prepare-joint --reference-media "${EFFECTWAM_REFERENCE_MEDIA:-data/robodojo_media}" \
    --xx-media "${EFFECTWAM_XX_MEDIA:-data/robodojo_media_xx_open}" --wan "$wan" --output "$joint" --resume "$@"
PYTHONPATH="$vl_deps:$PYTHONPATH" exec "$python_bin" -m xx_wam_mem.rynnbrain_vl_cache \
    --source "$joint" --output "${XX_WAM_MEM_PREPARED:-data/robodojo_joint_xx_open_rynnbrain8b_vl}" \
    --model-dir "$asset_root/weights/checkpoints/RynnBrain-8B" "$@"
