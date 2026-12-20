#!/bin/bash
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

if [[ "${action_type}" != "joint" ]]; then
    echo "[CLIENT][ERROR] FlashRUA outputs joint trajectories; use action_type=joint, got ${action_type}" >&2
    exit 1
fi

EXTRA_PY=""
if [[ -d "${SCRIPT_DIR}/runtime/flashrua" ]]; then
    EXTRA_PY="${SCRIPT_DIR}/runtime"
elif [[ -d "${SCRIPT_DIR}/../../src/flashrua" ]]; then
    EXTRA_PY="$(cd "${SCRIPT_DIR}/../../src" && pwd)"
fi
export PYTHONPATH="${EXTRA_PY:+${EXTRA_PY}:}${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export ROBODOJO_TASK_NAME="${task_name}"

echo "[CLIENT] policy=${policy_name}, task=${task_name}, server=${policy_server_ip}:${policy_server_port}"

# Debug mode can run directly with a Python binary or virtualenv path without requiring conda.
if [[ "${EVAL_ENV_TYPE:-}" == "debug" ]]; then
    client_python=""
    if [[ -f "${eval_env_conda_env}/bin/python" && -x "${eval_env_conda_env}/bin/python" ]]; then
        client_python="${eval_env_conda_env}/bin/python"
    elif [[ -f "${eval_env_conda_env}/.venv/bin/python" && -x "${eval_env_conda_env}/.venv/bin/python" ]]; then
        client_python="${eval_env_conda_env}/.venv/bin/python"
    elif [[ -f "${eval_env_conda_env}" && -x "${eval_env_conda_env}" ]]; then
        client_python="${eval_env_conda_env}"
    fi
    if [[ -n "${client_python}" ]]; then
        exec "${client_python}" "${UTILS_DIR}/debug_env_client.py" \
            --bench_name "${bench_name}" \
            --task_name "${task_name}" \
            --env_cfg_type "${env_cfg_type}" \
            --action_type "${action_type}" \
            --policy_name "${policy_name}" \
            --protocol ws \
            --host "${policy_server_ip}" \
            --port "${policy_server_port}" \
            --eval_batch false \
            --eval_episode_num "${FLASHRUA_DEBUG_EPISODES:-1}"
    fi
fi

exec bash "${UTILS_DIR}/setup_env_client.sh" \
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
