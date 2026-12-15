#!/usr/bin/env bash
set -euo pipefail
[[ $# == 6 && "$1" == RoboDojo_real && "$4" == ee && "$2" =~ ^[A-Za-z0-9._-]+$ && "$3" =~ ^[A-Za-z0-9_]+$ && "$5" =~ ^[0-9]+$ ]] || {
    echo 'Usage: bash train.sh RoboDojo_real RUN ENV_CFG ee SEED GPU_IDS' >&2
    exit 2
}
source "$(dirname "$0")/runtime.sh"
: "${ROBODOJO_REAL_DATASET:?Set the prepared LeRobot dataset directory}"
: "${SLA_BASE_CHECKPOINT:?Set the initial SLA params directory}"
: "${OMNIVGGT_CHECKPOINT:?Set the directory containing OmniVGGT.safetensors}"
: "${TRAIN_STEPS:?Set the requested number of training steps explicitly}"
[[ "$TRAIN_STEPS" =~ ^[1-9][0-9]*$ && "$6" =~ ^[0-9]+(,[0-9]+){3}$ ]] || {
    echo 'Expected positive TRAIN_STEPS and four comma-separated GPU IDs' >&2
    exit 2
}
for dir in "$ROBODOJO_REAL_DATASET" "$SLA_BASE_CHECKPOINT" "$OMNIVGGT_CHECKPOINT"; do
    [[ "$dir" == /* && -d "$dir" ]] || { echo "Missing absolute directory: $dir" >&2; exit 1; }
done
cd "$SLA_ROOT"
for asset in "$OMNIVGGT_CHECKPOINT/OmniVGGT.safetensors" assets/train_robodojo_real_slavae/norm_stats.json checkpoints/dinov2/dinov2_vitl14_reg4_pretrain.pth; do
    [[ -s "$asset" ]] || { echo "Missing training asset: $asset" >&2; exit 1; }
done
export CUDA_VISIBLE_DEVICES="$6"
exec python scripts/train_align.py train_robodojo_real_slavae \
    --exp-name "$1-$2-$3-$4-$5" --seed "$5" --num-train-steps "$TRAIN_STEPS" \
    --batch-size 32 --gradient-accumulation-steps 4 --num-workers 8 \
    --save-interval 2000 --log-interval 100 --fsdp-devices 4 \
    --align-vggt-devices 4 --align-feature-batch-size 8
