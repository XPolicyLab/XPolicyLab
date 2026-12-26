#!/bin/bash
# Standard 10-argument XPolicyLab evaluation entry for E5prit_RUA:
#   bash eval.sh <bench> <task> <ckpt> <env_cfg> <action> <seed> <policy_gpu> <env_gpu> <policy_env> <eval_env>
set -euo pipefail

if [[ $# -ne 10 ]]; then
    echo "Usage: $0 bench_name task_name ckpt_name env_cfg_type action_type seed policy_gpu_id env_gpu_id policy_env eval_env" >&2
    exit 2
fi

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
policy_gpu_id=${7}
env_gpu_id=${8}
policy_env=${9}
eval_env=${10}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

policy_server_port=$(bash "${UTILS_DIR}/get_free_port.sh")
policy_server_ip="localhost"
additional_info="ckpt_name=${ckpt_name},action_type=${action_type}"

_stop_group() {
    local label="$1"
    local pid="$2"
    [[ -n "${pid}" ]] || return 0
    echo "[MAIN] stop ${label} group ${pid}"
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    for _ in {1..20}; do
        if ! kill -0 -- "-${pid}" 2>/dev/null && ! kill -0 "${pid}" 2>/dev/null; then
            wait "${pid}" 2>/dev/null || true
            return 0
        fi
        sleep 0.25
    done
    kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
}

cleanup() {
    trap - EXIT INT TERM
    _stop_group "client" "${CLIENT_PID:-}"
    _stop_group "server" "${SERVER_PID:-}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "[MAIN] start E5prit_RUA server on ${policy_server_ip}:${policy_server_port}"
setsid bash "${SCRIPT_DIR}/setup_eval_policy_server.sh" \
    "${bench_name}" \
    "${task_name}" \
    "${ckpt_name}" \
    "${env_cfg_type}" \
    "${action_type}" \
    "${seed}" \
    "${policy_gpu_id}" \
    "${policy_env}" \
    "${policy_server_port}" \
    "${policy_server_ip}" &
SERVER_PID=$!

bash "${UTILS_DIR}/wait_for_policy_server.sh" \
    "${policy_server_ip}" "${policy_server_port}" "${SERVER_PID}" "Policy server" 1200

echo "[MAIN] start client, server=${policy_server_ip}:${policy_server_port}"
setsid bash "${SCRIPT_DIR}/setup_eval_env_client.sh" \
    "${bench_name}" \
    "${task_name}" \
    "${ckpt_name}" \
    "${env_cfg_type}" \
    "${action_type}" \
    "${seed}" \
    "${env_gpu_id}" \
    "${eval_env}" \
    "${additional_info}" \
    "${policy_server_port}" \
    "${policy_server_ip}" &
CLIENT_PID=$!

wait "${CLIENT_PID}"
CLIENT_PID=""
echo "[MAIN] eval finished"
