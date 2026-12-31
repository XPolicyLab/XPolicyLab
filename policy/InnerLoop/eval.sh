#!/bin/bash
# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/eval.sh (which follows XPolicyLab's policy/demo_policy/eval.sh).
# Changes: the same sequence written compactly (free port, server, wait for the server, client, cleanup of both
# process groups); no long request timeout is exported, because the policy answers "wait" while it plans.
# Standard ten-argument XPolicyLab entry: bench task ckpt env_cfg action seed policy_gpu env_gpu policy_env eval_env
set -euo pipefail
[[ $# -eq 10 ]] || { echo "Usage: $0 bench task checkpoint env_cfg action seed policy_gpu env_gpu policy_env eval_env" >&2; exit 2; }
bench_name=${1}; task_name=${2}; ckpt_name=${3}; env_cfg_type=${4}; action_type=${5}; seed=${6}
policy_gpu_id=${7}; env_gpu_id=${8}; policy_env=${9}; eval_env=${10}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"
port=$(bash "${UTILS_DIR}/get_free_port.sh")
additional_info="ckpt_name=${ckpt_name},action_type=${action_type}"
cleanup() {
    trap - EXIT INT TERM
    [[ -n "${CLIENT_PID:-}" ]] && { kill -TERM -- "-${CLIENT_PID}" 2>/dev/null || true; wait "${CLIENT_PID}" 2>/dev/null || true; }
    [[ -n "${SERVER_PID:-}" ]] && { kill -TERM -- "-${SERVER_PID}" 2>/dev/null || true; wait "${SERVER_PID}" 2>/dev/null || true; }
}
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
setsid bash "${SCRIPT_DIR}/setup_eval_policy_server.sh" "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" \
    "${action_type}" "${seed}" "${policy_gpu_id}" "${policy_env}" "${port}" &
SERVER_PID=$!
bash "${UTILS_DIR}/wait_for_policy_server.sh" localhost "${port}" "${SERVER_PID}" "Policy server" 1200
setsid bash "${SCRIPT_DIR}/setup_eval_env_client.sh" "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" \
    "${action_type}" "${seed}" "${env_gpu_id}" "${eval_env}" "${additional_info}" "${port}" localhost &
CLIENT_PID=$!
wait "$CLIENT_PID"; CLIENT_PID=
echo "[MAIN] eval finished"
