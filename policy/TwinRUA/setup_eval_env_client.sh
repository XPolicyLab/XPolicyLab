#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 10 ]]; then
    echo "Usage: $0 <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <env_gpu_id> <eval_env_conda_env> <additional_info> <policy_server_port> [policy_server_ip]" >&2
    exit 2
fi

bench_name="${1}"
task_name="${2}"
ckpt_name="${3}"
env_cfg_type="${4}"
action_type="${5}"
seed="${6}"
env_gpu_id="${7}"
eval_env_conda_env="${8}"
additional_info="${9}"
policy_server_port="${10}"
policy_server_ip="${11:-localhost}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

unset TWIN_RUA_API_KEY DEEPSEEK_API_KEY TWIN_RUA_API_KEY_FILE
export PYTHONDONTWRITEBYTECODE=1
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"

if ! command -v conda >/dev/null 2>&1; then
    for candidate in \
        "${HOME}/miniconda3/bin/conda" \
        "${HOME}/anaconda3/bin/conda" \
        "/opt/conda/bin/conda"; do
        if [[ -x "${candidate}" ]]; then
            export PATH="$(dirname "${candidate}"):${PATH}"
            break
        fi
    done
fi

echo "[CLIENT] policy=${policy_name}, task=${task_name}, server=${policy_server_ip}:${policy_server_port}"

if [[ "${EVAL_ENV_TYPE:-}" == "debug" && -x "${eval_env_conda_env}/bin/python" ]]; then
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/tools/activate_env.sh" "${eval_env_conda_env}"
    export PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
    exec env CUDA_VISIBLE_DEVICES="" python "${UTILS_DIR}/debug_env_client.py" \
        --bench_name "${bench_name}" \
        --task_name "${task_name}" \
        --env_cfg_type "${env_cfg_type}" \
        --action_type "${action_type}" \
        --policy_name "${policy_name}" \
        --protocol ws \
        --host "${policy_server_ip}" \
        --port "${policy_server_port}" \
        --eval_batch false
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
