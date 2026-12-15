#!/bin/bash
set -euo pipefail

# Usage: bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id>
if [[ $# -lt 6 ]]; then
    echo "Usage: bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id>" >&2
    exit 1
fi

bench_name=${1}
ckpt_name=${2}
env_cfg_type=${3}
action_type=${4}
seed=${5}
gpu_id=${6}
shift 6

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
WEBVLA_ROOT="${WEBVLA_REPO_ROOT:-${SCRIPT_DIR}/source_webvla}"
if [[ ! -d "${WEBVLA_ROOT}/scripts" ]]; then
    WEBVLA_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
fi
if [[ ! -d "${WEBVLA_ROOT}/scripts" ]]; then
    WEBVLA_ROOT="$(python -c 'import os, starVLA; print(os.path.dirname(os.path.dirname(os.path.abspath(starVLA.__file__))))' 2>/dev/null || true)"
fi

ACTION_DIM=$(bash "${XPL_ROOT}/utils/get_action_dim.sh" "${BENCH_ROOT}" "${env_cfg_type}" "${action_type}")
if [[ "${ACTION_DIM}" != "14" ]]; then
    echo "[Web-VLA] Expected 14-DoF dual-arm joint space (aloha_agilex / arx_x5), got ${ACTION_DIM}" >&2
    exit 1
fi

DATA_TAG="${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}"
RUN_ID="${DATA_TAG}-${seed}"
if [[ -z "${PRETRAINED_CKPT:-}" ]]; then
    for cand in \
        "${SCRIPT_DIR}/checkpoints/sft_before/pytorch_model.pt" \
        "${SCRIPT_DIR}/weights/sft_before/pytorch_model.pt" \
        "${WEBVLA_ROOT}/weights/sft_before/pytorch_model.pt"; do
        if [[ -f "${cand}" ]]; then
            PRETRAINED_CKPT="${cand}"
            break
        fi
    done
fi
PRETRAINED_CKPT="${PRETRAINED_CKPT:-${SCRIPT_DIR}/checkpoints/sft_before/pytorch_model.pt}"
NUM_PROCESSES=$(awk -F',' '{print NF}' <<< "${gpu_id}")

export PYTHONPATH="${WEBVLA_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${gpu_id}"
export ROBOTWIN_QPOS_NORMALIZATION_MODE=mean_std
export NO_ALBUMENTATIONS_UPDATE=1

if [[ -d "${SCRIPT_DIR}/data/${DATA_TAG}/Clean" ]]; then
    DATA_ROOT_ARG="${SCRIPT_DIR}/data/${DATA_TAG}"
    DATA_MIX_ARG="robotwin_clean_50_web_vla"
else
    export STARVLA_XPOLICY_DATASET_NAME="${DATA_TAG}"
    export STARVLA_XPOLICY_DATA_MIX="xpolicylab_runtime"
    DATA_ROOT_ARG="${SCRIPT_DIR}/data"
    DATA_MIX_ARG="xpolicylab_runtime"
fi

cd "${WEBVLA_ROOT}"
exec "${PYTHON:-python}" -m accelerate.commands.launch \
    --num_processes "${NUM_PROCESSES}" \
    --num_machines 1 \
    --mixed_precision bf16 \
    --dynamo_backend no \
    starVLA/training/train_robotwin_sft.py \
    --config_yaml "${WEBVLA_ROOT}/configs/robotwin_clean_sft.yaml" \
    --pretrained_checkpoint "${PRETRAINED_CKPT}" \
    --data_root_dir "${DATA_ROOT_ARG}" \
    --data_mix "${DATA_MIX_ARG}" \
    --run_root_dir "${SCRIPT_DIR}/checkpoints" \
    --run_id "${RUN_ID}" \
    --seed "${seed}" \
    "$@"
