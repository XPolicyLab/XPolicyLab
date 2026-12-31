#!/bin/bash
set -euo pipefail

bench_name=${1:?Usage: bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_ids>}
ckpt_name=${2:?Missing ckpt_name}
env_cfg_type=${3:?Missing env_cfg_type}
action_type=${4:?Missing action_type}
seed=${5:?Missing seed}
gpu_ids=${6:?Missing gpu_ids (e.g. 0,1,2,3,4,5,6,7)}

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${POLICY_DIR}/../.." && pwd)"
BENCH_ROOT="${BENCH_ROOT:-$(cd "${XPL_ROOT}/.." && pwd)}"

ACTION_DIM=$(bash "${XPL_ROOT}/utils/get_action_dim.sh" "${BENCH_ROOT}" "${env_cfg_type}" "${action_type}")
if [[ "${action_type}" != "joint" || "${ACTION_DIM}" != "14" ]]; then
    echo "[AlphaBrain2_0] Requires action_type=joint with 14D bimanual joints, got action_type=${action_type}, action_dim=${ACTION_DIM}" >&2
    exit 1
fi
echo "[AlphaBrain2_0] env_cfg_type=${env_cfg_type}, action_type=${action_type}, action_dim=${ACTION_DIM}"

ckpt_setting="${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}-${seed}"
data_setting="${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}"

default_pretrained="${POLICY_DIR}/checkpoints/AlphaBrain2_0-pretrained"
if [[ ! -d "${default_pretrained}" && -d "${BENCH_ROOT}/checkpoints/AlphaBrain2_0-pretrained" ]]; then
    default_pretrained="${BENCH_ROOT}/checkpoints/AlphaBrain2_0-pretrained"
fi

pretrained_ckpt="${PRETRAINED_CKPT:-${default_pretrained}}"
data_root="${DATA_ROOT:-${POLICY_DIR}/data/${data_setting}}"
output_dir="${OUTPUT_DIR:-${POLICY_DIR}/checkpoints/${ckpt_setting}}"

batch_size="${BATCH_SIZE:-26}"
grad_accum="${GRAD_ACCUM:-1}"
max_steps="${MAX_STEPS:-50000}"
warmup_steps="${WARMUP_STEPS:-50}"
action_lr="${ACTION_LR:-1.0e-5}"
min_lr_ratio="${MIN_LR_RATIO:-0.1}"
weight_decay="${WEIGHT_DECAY:-0.01}"
state_dropout="${STATE_DROPOUT:-0.15}"
history_state_dropout="${HISTORY_STATE_DROPOUT:-0.15}"
save_interval="${SAVE_INTERVAL:-5000}"
latest_interval="${LATEST_INTERVAL:-1000}"
log_interval="${LOG_INTERVAL:-20}"
num_workers="${NUM_WORKERS:-8}"
attn_impl="${ATTN_IMPLEMENTATION:-sdpa}"

nnodes="${NNODES:-1}"
node_rank="${NODE_RANK:-0}"
master_addr="${MASTER_ADDR:-127.0.0.1}"
master_port="${MASTER_PORT:-29500}"

IFS=',' read -ra GPU_ARR <<< "${gpu_ids}"
nproc=${#GPU_ARR[@]}

export CUDA_VISIBLE_DEVICES="${gpu_ids}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1

echo "[AlphaBrain2_0] Launching post-training (${nnodes} node(s) x ${nproc} GPU(s), max_steps=${max_steps})"
echo "[AlphaBrain2_0]   pretrained: ${pretrained_ckpt}"
echo "[AlphaBrain2_0]   data_root : ${data_root}"
echo "[AlphaBrain2_0]   output_dir: ${output_dir}"

dist_args=(--nproc_per_node="${nproc}")
if (( nnodes > 1 )); then
    dist_args+=(
        --nnodes="${nnodes}"
        --node_rank="${node_rank}"
        --rdzv_backend=c10d
        --rdzv_endpoint="${master_addr}:${master_port}"
    )
else
    dist_args+=(--standalone)
fi

extra_args=()
if [[ -n "${RESUME_CKPT:-}" ]]; then
    extra_args+=(--resume "${RESUME_CKPT}")
fi
if [[ -n "${MAX_EPISODES:-}" ]]; then
    extra_args+=(--max-episodes "${MAX_EPISODES}")
fi

python_bin="${PYTHON_BIN:-python}"

"${python_bin}" -m torch.distributed.run \
    "${dist_args[@]}" \
    "${POLICY_DIR}/train/train.py" \
    --pretrained-ckpt "${pretrained_ckpt}" \
    --data-root "${data_root}" \
    --output-dir "${output_dir}" \
    --batch-size "${batch_size}" \
    --grad-accum "${grad_accum}" \
    --max-steps "${max_steps}" \
    --warmup-steps "${warmup_steps}" \
    --action-lr "${action_lr}" \
    --min-lr-ratio "${min_lr_ratio}" \
    --weight-decay "${weight_decay}" \
    --state-dropout "${state_dropout}" \
    --history-state-dropout "${history_state_dropout}" \
    --freeze-vlm \
    --augment \
    --attn-implementation "${attn_impl}" \
    --save-interval "${save_interval}" \
    --latest-interval "${latest_interval}" \
    --log-interval "${log_interval}" \
    --num-workers "${num_workers}" \
    --seed "${seed}" \
    "${extra_args[@]}"
