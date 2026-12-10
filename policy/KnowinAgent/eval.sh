#!/usr/bin/env bash
# XPolicyLab RoboDojo entrypoint for KnowinAgent.
set -euo pipefail

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
env_gpu_id=$8
policy_env=${9}
eval_env=${10}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${XPOLICYLAB_ROOT:-${SCRIPT_DIR}/../..}" && pwd)"
if [[ ! -f "${XPL_ROOT}/setup_policy_server.py" || ! -d "${XPL_ROOT}/utils" ]]; then
    echo "[KnowinAgent][ERROR] set XPOLICYLAB_ROOT to the XPolicyLab checkout" >&2
    exit 2
fi
case "${EVAL_ENV_TYPE:-sim}" in
    sim|"")
        if [[ "${KNOWIN_AGENT_DRY_RUN:-0}" == "1" ]]; then
            echo "[KnowinAgent][ERROR] KNOWIN_AGENT_DRY_RUN=1 requires EVAL_ENV_TYPE=debug" >&2
            exit 2
        fi
        ;;
    debug) export KNOWIN_AGENT_DRY_RUN=1 ;;
    *) echo "[KnowinAgent][ERROR] supported EVAL_ENV_TYPE values: sim, debug" >&2; exit 2 ;;
esac

UTILS_DIR="${XPL_ROOT}/utils"
policy_name="$(basename "${SCRIPT_DIR}")"
policy_server_port=$(bash "${UTILS_DIR}/get_free_port.sh")
policy_server_ip=localhost
additional_info="policy=${policy_name},model=${KNOWIN_AGENT_MODEL:-gpt-6.2-astra},effort=${KNOWIN_AGENT_EFFORT:-xhigh},action_type=${action_type}"

cleanup() {
    local status=$?
    if [[ -n "${SERVER_PID:-}" ]]; then
        kill -TERM "${SERVER_PID}" 2>/dev/null || true
        if ! wait "${SERVER_PID}"; then
            echo "[KnowinAgent][ERROR] policy server cleanup failed" >&2
            if [[ "${status}" == "0" ]]; then status=1; fi
        fi
    fi
    trap - EXIT
    exit "${status}"
}
trap cleanup EXIT

echo "[KnowinAgent] starting policy server on ${policy_server_ip}:${policy_server_port}"
"${KNOWIN_AGENT_LAUNCH_PYTHON:-python3}" - "${SCRIPT_DIR}/setup_eval_policy_server.sh" \
    "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" "${action_type}" "${seed}" \
    "${policy_gpu_id}" "${policy_env}" "${policy_server_port}" "${policy_server_ip}" <<'PY' &
import os, signal, subprocess, sys, time

child = subprocess.Popen(["bash", *sys.argv[1:]], start_new_session=True)
stopping = False

def on_stop(signum, frame):
    global stopping
    stopping = True

def signal_group(sig):
    try:
        os.killpg(child.pid, sig)
    except ProcessLookupError:
        pass
    except PermissionError as exc:
        if child.poll() is None:
            print(f"[KnowinAgent][ERROR] unable to stop process group {child.pid}: {exc}", file=sys.stderr)
            sys.exit(1)

signal.signal(signal.SIGTERM, on_stop)
signal.signal(signal.SIGINT, on_stop)
deadline = None
while child.poll() is None:
    if stopping:
        if deadline is None:
            signal_group(signal.SIGTERM)
            deadline = time.monotonic() + 10.0
        elif time.monotonic() >= deadline:
            signal_group(signal.SIGKILL)
            deadline = float("inf")
    time.sleep(0.1)
sys.exit(0 if stopping else child.returncode)
PY
SERVER_PID=$!

if ! bash "${UTILS_DIR}/wait_for_policy_server.sh" "${policy_server_ip}" "${policy_server_port}" "${SERVER_PID}" \
        "Policy server" 1800 || ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "[KnowinAgent][ERROR] policy server failed to start" >&2
    exit 1
fi

echo "[KnowinAgent] starting RoboDojo client -> ${policy_server_ip}:${policy_server_port}"
bash "${SCRIPT_DIR}/setup_eval_env_client.sh" \
    "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" "${action_type}" "${seed}" \
    "${env_gpu_id}" "${eval_env}" "${additional_info}" "${policy_server_port}" "${policy_server_ip}"
echo "[MAIN] eval finished"
