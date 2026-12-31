#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 9 ]]; then
    echo "Usage: $0 <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <policy_gpu_id> <policy_conda_env> <policy_server_port> [policy_server_host]" >&2
    exit 2
fi

bench_name="${1}"
task_name="${2}"
ckpt_name="${3}"
env_cfg_type="${4}"
action_type="${5}"
seed="${6}"
policy_gpu_id="${7}"
policy_conda_env="${8}"
policy_server_port="${9}"
policy_server_host="${10:-localhost}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/tools/activate_env.sh" "${policy_conda_env}"
# shellcheck disable=SC1091
source "${XPL_ROOT}/utils/resolve_eval_env_type.sh"
mode="$(resolve_eval_env_type)"
debug_mode=False
if [[ "${mode}" == "debug" ]]; then
    debug_mode=True
    export CUDA_VISIBLE_DEVICES=""
else
    export CUDA_VISIBLE_DEVICES="${policy_gpu_id}"
    for lib in "${TWINRUA_ACTIVE_PREFIX}"/lib/python3*/site-packages/nvidia/*/lib; do
        if [[ -d "${lib}" ]]; then
            export LD_LIBRARY_PATH="${lib}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        fi
    done
fi

export PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"

echo "[SERVER] policy=${policy_name}, mode=${mode}, task=${task_name}, host=${policy_server_host}, port=${policy_server_port}"

exec env PYTHONWARNINGS=ignore::UserWarning \
    python "${XPL_ROOT}/setup_policy_server.py" \
    --config_path "${yaml_file}" \
    --overrides \
    "debug_mode=${debug_mode}" \
    "port=${policy_server_port}" \
    "host=${policy_server_host}" \
    "bench_name=${bench_name}" \
    "task_name=${task_name}" \
    "ckpt_name=${ckpt_name}" \
    "env_cfg_type=${env_cfg_type}" \
    "seed=${seed}" \
    "policy_name=${policy_name}" \
    "action_type=${action_type}"
