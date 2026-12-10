#!/bin/bash
# Start the evaluation environment client (debug stub or the official sim client).
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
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

# Debug mode: no Isaac. Use the eval env's python if it looks like a prefix,
# otherwise the ambient interpreter; debug_env_client needs numpy + the package.
if [[ "${EVAL_ENV_TYPE:-}" == debug ]]; then
    PYTHON_BIN="python"
    if [[ -n "${eval_env_conda_env}" && -x "${eval_env_conda_env}/bin/python" ]]; then
        PYTHON_BIN="${eval_env_conda_env}/bin/python"
    elif [[ -n "${eval_env_conda_env}" ]] && command -v conda >/dev/null 2>&1; then
        conda_base="$(conda info --base 2>/dev/null)" || conda_base=""
        if [[ -n "${conda_base}" && -f "${conda_base}/etc/profile.d/conda.sh" ]]; then
            # shellcheck disable=SC1090
            source "${conda_base}/etc/profile.d/conda.sh"
            conda activate "${eval_env_conda_env}" 2>/dev/null || true
            PYTHON_BIN="python"
        fi
    fi
    export PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
    exec "${PYTHON_BIN}" "${UTILS_DIR}/debug_env_client.py" --bench_name "$bench_name" --task_name "$task_name" \
        --env_cfg_type "$env_cfg_type" --policy_name "$policy_name" --protocol ws \
        --host "$policy_server_ip" --port "$policy_server_port" --eval_batch false \
        --eval_episode_num "${MATEBOT_DEBUG_EPISODES:-10}"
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
