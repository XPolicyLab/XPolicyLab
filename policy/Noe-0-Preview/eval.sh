#!/usr/bin/env bash
set -euo pipefail
bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
env_gpu_id=$8
policy_conda_env=$9
eval_env_conda_env=${10}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ "$(basename "$SCRIPT_DIR")" != "Noe-0-Preview" || ! -f "$XPL_ROOT/setup_policy_server.py" ]]; then
    echo "Place this adapter at XPolicyLab/policy/Noe-0-Preview before running this script." >&2
    exit 2
fi
UTILS_DIR="${XPL_ROOT}/utils"
policy_server_port=$(bash "${UTILS_DIR}/get_free_port.sh")
policy_server_ip=localhost
cleanup() {
    if [[ -n "${SERVER_PID:-}" ]]; then
        kill "${SERVER_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
bash "${SCRIPT_DIR}/setup_eval_policy_server.sh" \
    "$bench_name" "$task_name" "$ckpt_name" "$env_cfg_type" "$action_type" "$seed" \
    "$policy_gpu_id" "$policy_conda_env" "$policy_server_port" "$policy_server_ip" &
SERVER_PID=$!
bash "${UTILS_DIR}/wait_for_policy_server.sh" "$policy_server_ip" "$policy_server_port" "$SERVER_PID" "Policy server" 1200
bash "${SCRIPT_DIR}/setup_eval_env_client.sh" \
    "$bench_name" "$task_name" "$ckpt_name" "$env_cfg_type" "$action_type" "$seed" \
    "$env_gpu_id" "$eval_env_conda_env" "ckpt_name=${ckpt_name},action_type=${action_type}" \
    "$policy_server_port" "$policy_server_ip"
echo "[MAIN] eval finished"
