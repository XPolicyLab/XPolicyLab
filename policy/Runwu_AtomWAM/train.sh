#!/usr/bin/env bash
set -euo pipefail

# Standard XPolicyLab training entrypoint for Runwu_AtomWAM.
#
# Trains the World-Action Model (`wam/`) and writes inference-ready artifacts into:
#   policy/Runwu_AtomWAM/checkpoints/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>-<seed>/wam/
#
# Usage:
#   bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id>

usage() {
    cat <<'EOF'
Usage:
  bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id>

Environment variables:
  RUNWU_DATA_DIR              Override processed dataset directory
  RUNWU_OUTPUT_DIR            Override checkpoint output directory
  RUNWU_RAW_INPUT_DIR         Passed through if process_data.sh is auto-invoked
  RUNWU_RAW_DATA_ROOT         Passed through if process_data.sh is auto-invoked
  RUNWU_RAW_TASK_DIRS         Passed through if process_data.sh is auto-invoked
  RUNWU_INIT_WAM_CHECKPOINT   Warm-start WAM bundle dir (default: weights/wam)
  RUNWU_DIT_PATH              Optional Flux2Transformer2DModel dir if training without --init-checkpoint
  RUNWU_QWEN_VL_PATH          Base Qwen3-VL-4B-Instruct dir (default: weights/Qwen3-VL-4B-Instruct)
  RUNWU_VAE_PATH              Base FLUX.2-klein-base-4B/vae dir (default: weights/FLUX.2-klein-base-4B/vae)
  RUNWU_WAM_STEPS             WAM training steps (default: 100000)
  RUNWU_WAM_LOCAL_BATCH       WAM per-rank batch size (default: 4)
  RUNWU_WAM_GRAD_ACCUM        WAM gradient accumulation steps (default: 2)
  RUNWU_WAM_LR                WAM DiT learning rate (default: 2e-5)
  RUNWU_NNODES                Number of distributed training nodes (default: 1)
  RUNWU_NODE_RANK             Distributed node rank in [0, RUNWU_NNODES-1] (default: 0)
  RUNWU_MASTER_ADDR           Distributed master address (default: 127.0.0.1)
  RUNWU_MASTER_PORT           Distributed master port (default: auto free port)
  RUNWU_FREEZE_VLM_LORA       Freeze Qwen3-VL LoRA adapters: 1=frozen (default), 0=trainable
  RUNWU_VLM_LORA_LR_SCALE     WAM Qwen3-VL LoRA LR multiplier when unfrozen (default: 1.0)
  RUNWU_PREFIX_STEPS          Executed prefix horizon for upweighting (default: 8)
  RUNWU_PREFIX_WEIGHT         Prefix loss weight multiplier (default: 2.0)
  RUNWU_NUM_WORKERS           DataLoader workers per rank (default: 4)
  RUNWU_PYTHON                Python executable (default: python3)
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ $# -lt 6 ]]; then
    usage >&2
    exit 1
fi

bench_name=$1
ckpt_name=$2
env_cfg_type=$3
action_type=$4
seed=$5
gpu_id=$6

if [[ "${action_type}" != "joint" ]]; then
    echo "[Runwu_AtomWAM train] ERROR: action_type must be 'joint', got '${action_type}'." >&2
    exit 1
fi

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${POLICY_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

# Resolve packed action dimension through the shared XPolicyLab helper.
ACTION_DIM="$(bash "${UTILS_DIR}/get_action_dim.sh" "${BENCH_ROOT}" "${env_cfg_type}" "${action_type}")"

data_key="${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}"
ckpt_setting="${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}-${seed}"
data_dir="${RUNWU_DATA_DIR:-${POLICY_DIR}/data/${data_key}}"
ckpt_dir="${RUNWU_OUTPUT_DIR:-${POLICY_DIR}/checkpoints/${ckpt_setting}}"

PYTHON_BIN="${RUNWU_PYTHON:-python3}"
EXTRA_PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}"
if [[ -n "${RUNWU_ATOMWAM_REPO:-}" ]]; then
    EXTRA_PYTHONPATH="${RUNWU_ATOMWAM_REPO}:${EXTRA_PYTHONPATH}"
fi
export PYTHONPATH="${EXTRA_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# Auto-run data processing if expected processed artifacts are missing.
if [[ ! -f "${data_dir}/dataset_stats.json" || ! -f "${data_dir}/wam_index.pt" ]]; then
    echo "[Runwu_AtomWAM train] Processed dataset missing at ${data_dir}; running process_data.sh first."
    RUNWU_DATA_DIR="${data_dir}" RUNWU_PYTHON="${PYTHON_BIN}" \
        bash "${POLICY_DIR}/process_data.sh" \
            "${bench_name}" "${ckpt_name}" "${env_cfg_type}" "${action_type}" "${RUNWU_DATA_LIMIT:-}"
fi

# Parse GPU list (single GPU, comma-separated multi-GPU, or "cpu").
device_arg="cuda"
if [[ "${gpu_id}" == "cpu" ]]; then
    num_gpus=0
    device_arg="cpu"
    export CUDA_VISIBLE_DEVICES=""
elif [[ "${gpu_id}" == *,* ]]; then
    IFS=',' read -r -a gpu_arr <<< "${gpu_id}"
    num_gpus=${#gpu_arr[@]}
    export CUDA_VISIBLE_DEVICES="${gpu_id}"
else
    num_gpus=1
    export CUDA_VISIBLE_DEVICES="${gpu_id}"
fi

nnodes="${RUNWU_NNODES:-1}"
node_rank="${RUNWU_NODE_RANK:-0}"
master_addr="${RUNWU_MASTER_ADDR:-127.0.0.1}"
_next_port() {
    if [[ -n "${RUNWU_MASTER_PORT:-}" ]]; then
        echo "${RUNWU_MASTER_PORT}"
    elif [[ -x "${UTILS_DIR}/get_free_port.sh" ]]; then
        bash "${UTILS_DIR}/get_free_port.sh"
    else
        echo 29500
    fi
}

_launch_module() {
    local module_name=$1
    shift
    if (( nnodes > 1 || num_gpus > 1 )) || [[ "${RUNWU_USE_TORCHRUN:-0}" == "1" ]]; then
        local port
        port="$(_next_port)"
        "${PYTHON_BIN}" -m torch.distributed.run \
            --nnodes="${nnodes}" \
            --node_rank="${node_rank}" \
            --nproc_per_node="${num_gpus}" \
            --master_addr="${master_addr}" \
            --master_port="${port}" \
            -m "${module_name}" "$@"
    else
        env -u RANK -u LOCAL_RANK -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
            "${PYTHON_BIN}" -m "${module_name}" "$@"
    fi
}

mkdir -p "${ckpt_dir}"

echo "[Runwu_AtomWAM train] bench=${bench_name} ckpt=${ckpt_name} env=${env_cfg_type} action=${action_type} action_dim=${ACTION_DIM} seed=${seed}"
echo "[Runwu_AtomWAM train] gpus=${gpu_id} (nproc=${num_gpus}) data_dir=${data_dir} ckpt_dir=${ckpt_dir}"

qwen_vl_path="${RUNWU_QWEN_VL_PATH:-${POLICY_DIR}/weights/Qwen3-VL-4B-Instruct}"
vae_path="${RUNWU_VAE_PATH:-${POLICY_DIR}/weights/FLUX.2-klein-base-4B/vae}"
init_wam_ckpt="${RUNWU_INIT_WAM_CHECKPOINT:-${POLICY_DIR}/weights/wam}"
freeze_vlm_lora="${RUNWU_FREEZE_VLM_LORA:-1}"

wam_args=(
    --index "${data_dir}/wam_index.pt"
    --dataset-stats "${data_dir}/dataset_stats.json"
    --output-dir "${ckpt_dir}/wam"
    --qwen-path "${qwen_vl_path}"
    --vae-path "${vae_path}"
    --steps "${RUNWU_WAM_STEPS:-100000}"
    --local-batch "${RUNWU_WAM_LOCAL_BATCH:-4}"
    --grad-accum "${RUNWU_WAM_GRAD_ACCUM:-2}"
    --lr "${RUNWU_WAM_LR:-2e-5}"
    --vlm-lora-lr-scale "${RUNWU_VLM_LORA_LR_SCALE:-1.0}"
    --prefix-steps "${RUNWU_PREFIX_STEPS:-8}"
    --prefix-weight "${RUNWU_PREFIX_WEIGHT:-2.0}"
    --num-workers "${RUNWU_NUM_WORKERS:-4}"
    --log-every "${RUNWU_LOG_EVERY:-10}"
    --seed "${seed}"
    --device "${device_arg}"
)
if [[ "${freeze_vlm_lora}" == "0" || "${freeze_vlm_lora}" == "false" ]]; then
    wam_args+=(--no-freeze-vlm-lora)
else
    wam_args+=(--freeze-vlm-lora)
fi
if [[ -n "${RUNWU_DIT_PATH:-}" ]]; then
    wam_args+=(--dit-path "${RUNWU_DIT_PATH}")
elif [[ -d "${init_wam_ckpt}" ]]; then
    wam_args+=(--init-checkpoint "${init_wam_ckpt}")
else
    echo "[Runwu_AtomWAM train] ERROR: neither RUNWU_DIT_PATH nor init WAM checkpoint (${init_wam_ckpt}) exists." >&2
    echo "[Runwu_AtomWAM train] Run 'bash download_checkpoint.sh' or set RUNWU_INIT_WAM_CHECKPOINT." >&2
    exit 1
fi

echo "[Runwu_AtomWAM train] Starting WAM training -> ${ckpt_dir}/wam"
_launch_module runwu_atomwam.train_wam "${wam_args[@]}"

echo "[Runwu_AtomWAM train] Finished. Evaluate with:"
echo "  bash ${POLICY_DIR}/eval.sh ${bench_name} <task_name> ${ckpt_name} ${env_cfg_type} ${action_type} ${seed} <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>"
