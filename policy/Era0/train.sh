#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ $# -ge 6 ]] || { echo 'Usage: train.sh RoboDojo NAME arx_x5 ee SEED GPU_IDS [options] [training.key=value]' >&2; exit 2; }
bench=$1; name=$2; robot=$3; action=$4; seed=$5; gpus=$6; shift 6
[[ "$bench" == RoboDojo && "$robot" == arx_x5 && "$action" == ee ]] || { echo 'Supported: RoboDojo/arx_x5/ee' >&2; exit 2; }
[[ "$name" =~ ^[A-Za-z0-9_.-]+$ && "$name" != . && "$name" != .. ]] || { echo 'Invalid run name' >&2; exit 2; }
[[ "$gpus" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'GPU_IDS must be comma-separated device indices' >&2; exit 2; }
ERA0_TRAIN_CHECKPOINT="${ERA0_TRAIN_CHECKPOINT:-${POLICY_DIR}/checkpoints/era0-pretrained}"
resolve_python "${POLICY_ENV:-${POLICY_DIR}/.venv}"
export CUDA_VISIBLE_DEVICES="$gpus"
IFS=, read -ra gpu_array <<< "$gpus"
nproc=${#gpu_array[@]}
output="${ERA0_OUTPUT_DIR:-${POLICY_DIR}/checkpoints/${bench}-${name}-${robot}-${action}-${seed}_$(date +%F_%H%M%S)}"
dataset="${ERA0_DATASET_ROOT:-${POLICY_DIR}/data/${bench}-${name}-${robot}-${action}}"
args=("$bench" "$name" "$robot" "$action" "$seed" --checkpoint "$ERA0_TRAIN_CHECKPOINT" --dataset "$dataset" --output "$output" "$@")
for arg in "$@"; do
    if [[ "$arg" == --dry-run ]]; then
        export WORLD_SIZE="$(( ${NNODES:-1} * nproc ))"
        exec "$PYTHON_BIN" -m XPolicyLab.policy.Era0.training.train "${args[@]}"
    fi
done
exec "$PYTHON_BIN" -m torch.distributed.run --nproc_per_node="$nproc" \
    --nnodes="${NNODES:-1}" --node_rank="${NODE_RANK:-0}" \
    --master_addr="${MASTER_ADDR:-127.0.0.1}" --master_port="${MASTER_PORT:-29500}" \
    -m XPolicyLab.policy.Era0.training.train "${args[@]}"
