#!/bin/bash
set -euo pipefail

if [[ $# -ne 10 ]]; then
    echo "Usage: bash eval.sh <bench> <task> <checkpoint> <robot> <action> <seed> <policy_gpu> <env_gpu> <policy_env> <eval_env>" >&2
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

SERVER_SCRIPT="${SCRIPT_DIR}/setup_eval_policy_server.sh"
CLIENT_SCRIPT="${SCRIPT_DIR}/setup_eval_env_client.sh"

policy_server_port=$(bash "${UTILS_DIR}/get_free_port.sh")
policy_server_ip="localhost"

# RoboDojo uses additional_info as a path component. Only the policy sees the full path.
ckpt_label="$(basename -- "${ckpt_name}")"
ckpt_label="${ckpt_label//[^A-Za-z0-9_.-]/_}"
additional_info="ckpt_name=${ckpt_label},action_type=${action_type}"

cleanup() {
    local status=$?
    if [[ -n "${SERVER_PID:-}" ]]; then
        if (( status == 0 )); then
            kill -INT "${SERVER_PID}" 2>/dev/null || true
        else
            kill -TERM "${SERVER_PID}" 2>/dev/null || true
        fi
        wait "${SERVER_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

echo "[MAIN] start server, policy_server_port=${policy_server_port}"

# Bash ignores SIGINT in background jobs. Restore it for the WebSocket server's shutdown handler.
env --default-signal=INT bash "${SERVER_SCRIPT}" \
    "${bench_name}" \
    "${task_name}" \
    "${ckpt_name}" \
    "${env_cfg_type}" \
    "${action_type}" \
    "${seed}" \
    "${policy_gpu_id}" \
    "${policy_env}" \
    "${policy_server_port}" &

SERVER_PID=$!

# Managed startup loads SGLang before the WAM.
startup_timeout=1200
if [[ -n "${VLM_GPU_ID:-}" ]]; then
    startup_timeout=2400
fi
bash "${UTILS_DIR}/wait_for_policy_server.sh" "${policy_server_ip}" "${policy_server_port}" "${SERVER_PID}" "Policy server" "${startup_timeout}"

echo "[MAIN] start client, server=${policy_server_ip}:${policy_server_port}"

bash "${CLIENT_SCRIPT}" \
    "${bench_name}" \
    "${task_name}" \
    "${ckpt_label}" \
    "${env_cfg_type}" \
    "${action_type}" \
    "${seed}" \
    "${env_gpu_id}" \
    "${eval_env}" \
    "${additional_info}" \
    "${policy_server_port}" \
    "${policy_server_ip}"

echo "[MAIN] eval finished"
