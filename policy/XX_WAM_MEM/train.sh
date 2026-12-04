#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/paths.sh"
if [[ $# -lt 6 || $1 != RoboDojo || $3 != arx_x5 || $4 != ee ]]; then
    echo "Usage: $0 RoboDojo s020000 arx_x5 ee TRAIN_SEED GPU_IDS [training overrides]" >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="$6"
export XX_WAM_MEM_ENV="${XX_WAM_MEM_ENV:-${CONDA_PREFIX:?Activate the policy environment}}"
IFS=',' read -ra gpus <<< "$6"
export NPROC_PER_NODE="${NPROC_PER_NODE:-${#gpus[@]}}" NNODES="${NNODES:-1}"
seed="$5"
shift 6
exec bash "$source_root/train_submit_xx_wam_rb.sh" "seed=$seed" "$@"
