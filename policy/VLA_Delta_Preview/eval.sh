#!/bin/bash
set -euo pipefail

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

policy_server_port=$(bash "${UTILS_DIR}/get_free_port.sh")
policy_server_ip="localhost"

# Keep paths intact for loading and use a safe label for RoboDojo.
label=$(python3 - "$ckpt_name" <<'PY'
import hashlib, os, re, sys
raw = sys.argv[1]
if re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", raw):
    print(raw)
else:
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.basename(os.path.normpath(raw)))
    print((stem or "model")[:80] + "-" + hashlib.sha256(raw.encode()).hexdigest()[:12])
PY
)
export VLA_DELTA_POLICY_SEED="${VLA_DELTA_POLICY_SEED:-$seed}"
export VLA_DELTA_POSTPROCESS="${VLA_DELTA_POSTPROCESS:-1}"
[[ "$VLA_DELTA_POLICY_SEED" =~ ^[0-9]{1,18}$ && "$VLA_DELTA_POSTPROCESS" =~ ^[01]$ ]] || {
    echo "Expected a nonnegative policy seed and postprocess flag 0 or 1" >&2
    exit 2
}
additional_info="ckpt_name=${label},action_type=${action_type},noise=${VLA_DELTA_POLICY_SEED},post=${VLA_DELTA_POSTPROCESS}"
echo "[RUN] layout_seed=$seed $additional_info"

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
    "${policy_server_port}" &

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
