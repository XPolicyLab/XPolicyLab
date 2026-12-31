#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
env_cfg_type=${4}
seed=${6}
env_gpu_id=${7}
eval_env_conda_env=${8}
additional_info=${9}
policy_server_port=${10}
policy_server_ip=${11:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[CLIENT] policy=${policy_name}, task=${task_name}, server=${policy_server_ip}:${policy_server_port}"

if [[ "${EVAL_ENV_TYPE:-sim}" == sim ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${eval_env_conda_env}"
    export CUDA_VISIBLE_DEVICES="${env_gpu_id}"
    exec python -u "${XPL_ROOT}/policy/mevoy_eval.py" \
        --bench_name "${bench_name}" --task_name "${task_name}" --env_cfg_type "${env_cfg_type}" \
        --policy_name "${policy_name}" --host "${policy_server_ip}" --port "${policy_server_port}" \
        --root_dir "${BENCH_ROOT}" --device_id "${env_gpu_id}" --seed "${seed}" \
        --additional_info "${additional_info}"
fi

bash "${UTILS_DIR}/setup_env_client.sh" \
    "${UTILS_DIR}" \
    "${yaml_file}" \
    "${eval_env_conda_env}" \
    "${policy_server_port}" \
    "${bench_name}" \
    "${task_name}" \
    "${env_cfg_type}" \
    "${policy_name}" \
    "${additional_info}" \
    "${BENCH_ROOT}" \
    "${seed}" \
    "${env_gpu_id}" \
    "${policy_server_ip}"
