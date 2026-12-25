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

no_proxy_entry="${policy_server_ip},localhost,127.0.0.1"
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}${no_proxy_entry}"
export no_proxy="${no_proxy:+${no_proxy},}${no_proxy_entry}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

if [[ "${EVAL_ENV_TYPE:-sim}" != "debug" ]]; then
    additional_info+=",num_workers=1,expert_check=true"
    if [[ -z "${ROBOTWIN_EVAL_ARGS_FILE:-}" ]]; then
        if [[ -n "${WEBVLA_TASK_CONFIG:-}" ]]; then
            additional_info+=",task_config=${WEBVLA_TASK_CONFIG}"
        fi
        instr_type="${WEBVLA_INSTRUCTION_TYPE:-unseen}"
        additional_info+=",instruction_type=${instr_type}"
        if [[ -n "${WEBVLA_TEST_NUM:-}" ]]; then
            additional_info+=",test_num=${WEBVLA_TEST_NUM}"
        fi
    fi
fi

echo "[CLIENT] policy=${policy_name}, task=${task_name}, server=${policy_server_ip}:${policy_server_port}"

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
