#!/bin/bash
# Start the XPolicyLab debug or RoboDojo simulation environment client for E5prit_RUA.
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
env_gpu_id=${7}
eval_env=${8}
additional_info=${9}
policy_server_port=${10}
policy_server_ip=${11:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"
policy_name="$(basename "${SCRIPT_DIR}")"

resolve_python() {
    local env_spec="$1"
    if [[ "${env_spec}" == "uv" ]]; then
        for uv_py in "${ROBODOJO_ROOT:-${BENCH_ROOT}}/.venv/bin/python" "${BENCH_ROOT}/RoboDojo-eval/.venv/bin/python" "${BENCH_ROOT}/.venv/bin/python"; do
            if [[ -x "${uv_py}" ]]; then
                echo "${uv_py}"
                return 0
            fi
        done
    fi
    if [[ -x "${env_spec}/bin/python" ]]; then
        echo "${env_spec}/bin/python"
        return 0
    fi
    if [[ -x "${env_spec}/bin/python3" ]]; then
        echo "${env_spec}/bin/python3"
        return 0
    fi
    if [[ -f "${env_spec}" && -x "${env_spec}" ]]; then
        echo "${env_spec}"
        return 0
    fi
    if command -v conda >/dev/null 2>&1; then
        # shellcheck disable=SC1091
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate "${env_spec}"
        command -v python
        return 0
    fi
    for conda_dir in "${HOME}/miniconda3" "${HOME}/anaconda3" "${HOME}/miniforge3" "/opt/conda"; do
        if [[ -f "${conda_dir}/etc/profile.d/conda.sh" ]]; then
            # shellcheck disable=SC1091
            source "${conda_dir}/etc/profile.d/conda.sh"
            conda activate "${env_spec}"
            command -v python
            return 0
        fi
    done
    echo "[CLIENT] eval environment not found: ${env_spec}" >&2
    return 1
}

PYTHON="$(resolve_python "${eval_env}")"
export PATH="$(dirname "${PYTHON}"):${PATH}"
# Isaac Sim / Kit and loopback ws://localhost must never route through external proxies.
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
export NO_PROXY="127.0.0.1,localhost,::1"
export no_proxy="127.0.0.1,localhost,::1"

# shellcheck source=/dev/null
source "${UTILS_DIR}/resolve_eval_env_type.sh"
eval_env_mode="$(resolve_eval_env_type)" || exit 1

echo "[CLIENT] policy=${policy_name} task=${task_name} server=${policy_server_ip}:${policy_server_port} mode=${eval_env_mode}"

if [[ "${eval_env_mode}" == "debug" ]]; then
    PYTHONPATH="${XPL_ROOT}:${BENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON}" "${UTILS_DIR}/debug_env_client.py" \
        --bench_name "${bench_name}" \
        --task_name "${task_name}" \
        --env_cfg_type "${env_cfg_type}" \
        --action_type "${action_type}" \
        --policy_name "${policy_name}" \
        --protocol ws \
        --host "${policy_server_ip}" \
        --port "${policy_server_port}" \
        --eval_batch false
elif [[ "${eval_env_mode}" == "sim" ]]; then
    bash "${BENCH_ROOT}/scripts/eval_policy.sh" \
        --task_name "${task_name}" \
        --env_cfg_type "${env_cfg_type}" \
        --policy_name "${policy_name}" \
        --host "${policy_server_ip}" \
        --port "${policy_server_port}" \
        --protocol ws \
        --eval_batch false \
        --root_dir "${BENCH_ROOT}" \
        --device_id "${env_gpu_id}" \
        --additional_info "${additional_info}" \
        --seed "${seed}"
else
    echo "[CLIENT] ${policy_name} does not support eval mode: ${eval_env_mode}" >&2
    exit 1
fi
