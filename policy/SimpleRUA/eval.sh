#!/usr/bin/env bash
# Official RoboDojo / XPolicyLab 10-argument evaluation entrypoint for SimpleRUA.
# Usage (invoked by RoboDojo scripts/robodojo.sh or directly from XPolicyLab/policy/SimpleRUA/):
#   bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> \
#                <seed> <policy_gpu_id> <env_gpu_id> <policy_uv_env> <eval_env_conda_env>
set -euo pipefail

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
env_gpu_id=$8
policy_uv_env=${9:-uv}
eval_env_conda_env=${10}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"
SERVER_SCRIPT="${SCRIPT_DIR}/setup_eval_policy_server.sh"
CLIENT_SCRIPT="${SCRIPT_DIR}/setup_eval_env_client.sh"

export XPL_POLICY_NAME="${XPL_POLICY_NAME:-$(basename "${SCRIPT_DIR}")}"
export XPL_DEPLOY_YML="${XPL_DEPLOY_YML:-${SCRIPT_DIR}/deploy.yml}"

# Leave the policy adapter directory before starting Python helpers.
cd "${XPL_ROOT}"

policy_server_port="$(bash "${UTILS_DIR}/get_free_port.sh")"
policy_server_ip="localhost"
export ROBODOJO_RUN_ID="${ROBODOJO_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_$$_${RANDOM}}"

model_tag="${RUI_MODEL:-gpt-6.3-astra}"
effort_tag="${RUI_EFFORT:-xhigh}"
additional_info="ckpt_name=${ckpt_name},model=${model_tag},effort=${effort_tag},action_type=${action_type}"

cleanup() {
    if [[ -n "${SERVER_PID:-}" ]]; then
        kill -TERM -- -"${SERVER_PID}" 2>/dev/null \
            || kill "${SERVER_PID}" 2>/dev/null \
            || true
    fi
}
trap cleanup EXIT

echo "[MAIN] start ${XPL_POLICY_NAME} policy server, port=${policy_server_port}"
if command -v setsid >/dev/null 2>&1; then
    setsid bash "${SERVER_SCRIPT}" \
        "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" \
        "${action_type}" "${seed}" "${policy_gpu_id}" "${policy_uv_env}" \
        "${policy_server_port}" "${policy_server_ip}" &
else
    bash "${SERVER_SCRIPT}" \
        "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" \
        "${action_type}" "${seed}" "${policy_gpu_id}" "${policy_uv_env}" \
        "${policy_server_port}" "${policy_server_ip}" &
fi
SERVER_PID=$!

bash "${UTILS_DIR}/wait_for_policy_server.sh" \
    "${policy_server_ip}" "${policy_server_port}" "${SERVER_PID}" \
    "Policy server" 1200

echo "[MAIN] start ${XPL_POLICY_NAME} client, server=${policy_server_ip}:${policy_server_port}"
bash "${CLIENT_SCRIPT}" \
    "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" \
    "${action_type}" "${seed}" "${env_gpu_id}" "${eval_env_conda_env}" \
    "${additional_info}" "${policy_server_port}" "${policy_server_ip}"

echo "[MAIN] ${XPL_POLICY_NAME} eval finished"
