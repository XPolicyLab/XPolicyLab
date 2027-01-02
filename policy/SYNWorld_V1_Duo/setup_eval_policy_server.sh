#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
policy_gpu_id=${7}
policy_env=${8}
policy_server_port=${9}
policy_server_host=${10:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[SERVER] policy=${policy_name}, task=${task_name}, policy_server_port=${policy_server_port}"

if [[ "${policy_env}" == "uv" ]]; then
    policy_env="${SCRIPT_DIR}/.venv"
    if [[ ! -x "${policy_env}/bin/python" ]]; then
        echo "[SERVER] Run bash ${SCRIPT_DIR}/install.sh to create the policy environment." >&2
        exit 1
    fi
fi

if [[ -x "${policy_env}/bin/python" ]]; then
    policy_python="${policy_env}/bin/python"
elif [[ -f "${policy_env}" && -x "${policy_env}" ]]; then
    policy_python="${policy_env}"
else
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${policy_env}"
    policy_python=python
fi
unset PYTHONPATH

server="${XPL_ROOT}/setup_policy_server.py"
if [[ -n "${VLM_GPU_ID:-}" ]]; then
    server="${SCRIPT_DIR}/serve_with_vlm.py"
fi

exec env \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    "${policy_python}" "${server}" \
        --config_path "${yaml_file}" \
        --overrides \
            port="${policy_server_port}" \
            host="${policy_server_host}" \
            bench_name="${bench_name}" \
            task_name="${task_name}" \
            ckpt_name="${ckpt_name}" \
            env_cfg_type="${env_cfg_type}" \
            seed="${seed}" \
            policy_name="${policy_name}" \
            action_type="${action_type}"
