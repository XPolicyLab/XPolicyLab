#!/bin/bash
set -euo pipefail

if [[ $# != 10 ]]; then
    echo 'Usage: bash eval.sh RoboDojo TASK BUNDLE arx_x5 ee SEED POLICY_GPU ENV_GPU POLICY_ENV EVAL_ENV' >&2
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
policy_conda_env=${9}
eval_env_conda_env=${10}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

SERVER_SCRIPT="${SCRIPT_DIR}/setup_eval_policy_server.sh"
CLIENT_SCRIPT="${SCRIPT_DIR}/setup_eval_env_client.sh"

source "$UTILS_DIR/resolve_eval_env_type.sh"
mode=$(resolve_eval_env_type)
if [[ $bench_name != RoboDojo || $env_cfg_type != arx_x5 || $action_type != ee || $mode == real_world ]]; then
    echo 'Only RoboDojo arx_x5 ee (sim or debug) is supported.' >&2
    exit 2
fi
bash "$SCRIPT_DIR/setup_hwm0.sh" --check
if [[ ! -s $ckpt_name/SHA256SUMS ]]; then
    echo 'Expected a posttrain bundle directory containing SHA256SUMS.' >&2
    exit 2
fi

additional_info="ckpt_name=$(basename -- "$ckpt_name"),action_type=${action_type}"
ckpt_name=$(cd -- "$ckpt_name" && pwd -P)
(cd "$ckpt_name" && sha256sum --strict -c SHA256SUMS)
HWM0_CHECKPOINT_SHA256=$(sha256sum "$ckpt_name/SHA256SUMS" | cut -d' ' -f1)
export HWM0_CHECKPOINT_SHA256
export PYTHONPATH="$BENCH_ROOT:$XPL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ $mode == sim ]]; then
    : "${AGENT_PYTHON:?}" "${PLANNER_MODEL:?}" "${PLANNER_PROVIDER_URL:?}" "${HORIZON_ROBOT_AGENT_API_KEY:?}"
    if [[ $AGENT_PYTHON != /* || ! -f $AGENT_PYTHON || ! -x $AGENT_PYTHON ]]; then
        echo 'AGENT_PYTHON must be an absolute executable file path.' >&2
        exit 2
    fi
    output_root=${HRA_OUTPUT_ROOT:-$PWD}
    mkdir -p -- "$output_root"
    OFFICIAL_OUTPUT=$(mktemp -d "$(cd -- "$output_root" && pwd -P)/horizon-XXXXXXXX")
    export OFFICIAL_OUTPUT
    echo "Agent output: $OFFICIAL_OUTPUT"
fi
policy_server_port=$(bash "${UTILS_DIR}/get_free_port.sh")
policy_server_ip=127.0.0.1

cleanup() {
    if [[ -n "${SERVER_PID:-}" ]]; then
        echo "[MAIN] kill server ${SERVER_PID}"
        kill "${SERVER_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

echo "[MAIN] start server, policy_server_port=${policy_server_port}"

bash "${SERVER_SCRIPT}" \
    "${bench_name}" \
    "${task_name}" \
    "${ckpt_name}" \
    "${env_cfg_type}" \
    "${action_type}" \
    "${seed}" \
    "${policy_gpu_id}" \
    "${policy_conda_env}" \
    "${policy_server_port}" "${policy_server_ip}" &

SERVER_PID=$!

bash "${UTILS_DIR}/wait_for_policy_server.sh" "${policy_server_ip}" "${policy_server_port}" "${SERVER_PID}" "Policy server" 1200

echo "[MAIN] start client, server=${policy_server_ip}:${policy_server_port}"

bash "${CLIENT_SCRIPT}" \
    "${bench_name}" \
    "${task_name}" \
    "${ckpt_name}" \
    "${env_cfg_type}" \
    "${action_type}" \
    "${seed}" \
    "${env_gpu_id}" \
    "${eval_env_conda_env}" \
    "${additional_info}" \
    "${policy_server_port}" \
    "${policy_server_ip}"

echo "[MAIN] eval finished"
