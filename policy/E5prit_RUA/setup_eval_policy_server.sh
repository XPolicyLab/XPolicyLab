#!/bin/bash
# Start the XPolicyLab WebSocket policy server for E5prit_RUA.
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

if [[ "${env_cfg_type}" != "arx_x5" || "${action_type}" != "joint" ]]; then
    echo "[SERVER] E5prit_RUA supports env_cfg_type=arx_x5 and action_type=joint (got ${env_cfg_type} / ${action_type})" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
REAL_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"

if [[ -f "${REAL_DIR}/e5prit_rua/__init__.py" ]]; then
    E5PRIT_ROOT="${REAL_DIR}"
else
    E5PRIT_ROOT="$(cd "${REAL_DIR}/../.." && pwd)"
fi

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${SCRIPT_DIR}/deploy.yml"

resolve_python() {
    local env_spec="$1"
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
    echo "[SERVER] policy environment not found: ${env_spec}" >&2
    return 1
}

PYTHON="$(resolve_python "${policy_env}")"
echo "[SERVER] policy=${policy_name} task=${task_name} port=${policy_server_port} python=${PYTHON} root=${E5PRIT_ROOT}"

exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONWARNINGS=ignore::UserWarning \
    NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost,::1" \
    no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost,::1" \
    E5PRIT_RUA_ROOT="${E5PRIT_ROOT}" \
    PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}:${E5PRIT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    "${PYTHON}" "${XPL_ROOT}/setup_policy_server.py" \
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
            action_type="${action_type}" \
            gpu_id="${policy_gpu_id}"
