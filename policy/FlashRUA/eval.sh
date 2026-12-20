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
UTILS_DIR="${XPL_ROOT}/utils"
SERVER_SCRIPT="${SCRIPT_DIR}/setup_eval_policy_server.sh"
CLIENT_SCRIPT="${SCRIPT_DIR}/setup_eval_env_client.sh"

# RoboDojo may invoke this script from the adapter directory; leave it before launching helpers.
cd "${XPL_ROOT}"

if [[ "${action_type}" != "joint" ]]; then
    echo "[MAIN][ERROR] FlashRUA outputs joint trajectories; use action_type=joint, not ${action_type}" >&2
    exit 1
fi

# Resolve self-contained runtime or source-repo root cleanly.
FLASHRUA_CODE_PATH=""
if [[ -n "${FLASHRUA_SRC:-}" && -d "${FLASHRUA_SRC}/flashrua" ]]; then
    FLASHRUA_CODE_PATH="${FLASHRUA_SRC}"
elif [[ -d "${SCRIPT_DIR}/runtime/flashrua" ]]; then
    FLASHRUA_CODE_PATH="${SCRIPT_DIR}/runtime"
elif [[ -d "${SCRIPT_DIR}/../../src/flashrua" ]]; then
    FLASHRUA_CODE_PATH="$(cd "${SCRIPT_DIR}/../../src" && pwd)"
fi

if [[ -n "${FLASHRUA_MODELS_DIR:-}" ]]; then
    MODELS_DIR="${FLASHRUA_MODELS_DIR}"
elif [[ -f "${SCRIPT_DIR}/../../pyproject.toml" && -d "${SCRIPT_DIR}/../../.models" ]]; then
    MODELS_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)/.models"
else
    MODELS_DIR="${SCRIPT_DIR}/checkpoints/models"
fi
export FLASHRUA_MODELS_DIR="${MODELS_DIR}"

_resolve_python() {
    local target="${1}"
    if [[ -f "${target}/bin/python" && -x "${target}/bin/python" ]]; then
        echo "${target}/bin/python"
    elif [[ -f "${target}/.venv/bin/python" && -x "${target}/.venv/bin/python" ]]; then
        echo "${target}/.venv/bin/python"
    elif [[ -f "${target}" && -x "${target}" ]]; then
        echo "${target}"
    else
        local base
        base="$(conda info --base 2>/dev/null || true)"
        if [[ -n "${base}" && -x "${base}/envs/${target}/bin/python" ]]; then
            echo "${base}/envs/${target}/bin/python"
        else
            command -v python3 || command -v python
        fi
    fi
}

_spawn_bg() {
    if command -v setsid >/dev/null 2>&1; then
        setsid "$@" &
    else
        "$@" &
    fi
}

POLICY_PY="$(_resolve_python "${policy_conda_env}")"
policy_server_port=$(bash "${UTILS_DIR}/get_free_port.sh")
policy_server_ip="localhost"
additional_info="ckpt_name=${ckpt_name},action_type=${action_type},model=${FLASHRUA_MODEL:-gpt-6.3-astra-max}"

PIDS=()
_CLEANED=0
cleanup() {
    if [[ "${_CLEANED}" -eq 1 ]]; then
        return 0
    fi
    _CLEANED=1
    local pid
    for pid in "${PIDS[@]:-}"; do
        kill -TERM -- -"${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    done
    local alive=0
    for _ in 1 2 3 4 5 6; do
        alive=0
        for pid in "${PIDS[@]:-}"; do
            if kill -0 "${pid}" 2>/dev/null; then
                alive=1
                break
            fi
        done
        [[ "${alive}" -eq 0 ]] && break
        sleep 0.5
    done
    if [[ "${alive}" -eq 1 ]]; then
        for pid in "${PIDS[@]:-}"; do
            kill -KILL -- -"${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
        done
    fi
}
on_signal() {
    local rc="${1:-143}"
    echo "[MAIN] caught signal (exit ${rc}); cleaning up child process groups..." >&2
    cleanup
    exit "${rc}"
}
trap cleanup EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
trap 'on_signal 129' HUP

# Turnkey startup: automatically launch local SAM3 and Metric-3D (FoundationStereo)
# if their URLs are not already supplied by the caller (skipped in EVAL_ENV_TYPE=debug).
if [[ "${EVAL_ENV_TYPE:-sim}" != "debug" && -z "${FLASHRUA_SAM3_URL:-}" ]]; then
    sam3_port=$(bash "${UTILS_DIR}/get_free_port.sh")
    sam3_py="${FLASHRUA_SAM3_PYTHON:-${POLICY_PY}}"
    sam3_ckpt="${FLASHRUA_SAM3_CKPT:-${MODELS_DIR}/sam3/sam3.pt}"
    _spawn_bg env \
        PYTHONPATH="${FLASHRUA_CODE_PATH:+${FLASHRUA_CODE_PATH}:}${PYTHONPATH:-}" \
        CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
        "${sam3_py}" -u -m flashrua.env.robodojo.serve_perception \
            --checkpoint "${sam3_ckpt}" \
            ${FLASHRUA_DEPTH_MODEL:+--depth-model "${FLASHRUA_DEPTH_MODEL}"} \
            --host 127.0.0.1 --port "${sam3_port}" --device cuda:0
    SAM3_PID=$!
    PIDS+=("${SAM3_PID}")
    export FLASHRUA_SAM3_URL="http://127.0.0.1:${sam3_port}"
    sam3_ready=0
    for _ in $(seq 1 120); do
        if curl -sf --noproxy '*' "${FLASHRUA_SAM3_URL}/health" >/dev/null 2>&1; then
            sam3_ready=1
            break
        fi
        if ! kill -0 "${SAM3_PID}" 2>/dev/null; then
            echo "[MAIN][ERROR] SAM3 perception server exited prematurely (PID=${SAM3_PID})." >&2
            exit 1
        fi
        sleep 1
    done
    if [[ "${sam3_ready}" -ne 1 ]]; then
        echo "[MAIN][ERROR] SAM3 perception server failed health check at ${FLASHRUA_SAM3_URL}/health." >&2
        exit 1
    fi
fi

if [[ "${EVAL_ENV_TYPE:-sim}" != "debug" && -z "${FLASHRUA_METRIC3D_URL:-}" ]]; then
    if [[ -f "${MODELS_DIR}/foundation_stereo/pretrained_models/23-51-11/model_best_bp2.pth" ]]; then
        m3d_port=$(bash "${UTILS_DIR}/get_free_port.sh")
        m3d_py="${FLASHRUA_METRIC3D_PYTHON:-${POLICY_PY}}"
        m3d_extra_args=(--no-moge)
        if [[ "${FLASHRUA_ENABLE_MOGE3:-0}" == "1" && -f "${MODELS_DIR}/moge-3-vitg/model.pt" ]]; then
            m3d_extra_args=(--moge-resolution-level 7)
        fi
        _spawn_bg env \
            PYTHONPATH="${FLASHRUA_CODE_PATH:+${FLASHRUA_CODE_PATH}:}${PYTHONPATH:-}" \
            CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
            "${m3d_py}" -u -m flashrua.env.robodojo.serve_metric3d \
                --host 127.0.0.1 --port "${m3d_port}" --fs-iters 16 "${m3d_extra_args[@]}"
        M3D_PID=$!
        PIDS+=("${M3D_PID}")
        export FLASHRUA_METRIC3D_URL="http://127.0.0.1:${m3d_port}"
        m3d_ready=0
        for _ in $(seq 1 120); do
            if curl -sf --noproxy '*' "${FLASHRUA_METRIC3D_URL}/health" >/dev/null 2>&1; then
                m3d_ready=1
                break
            fi
            if ! kill -0 "${M3D_PID}" 2>/dev/null; then
                echo "[MAIN][ERROR] Metric-3D server exited prematurely (PID=${M3D_PID})." >&2
                exit 1
            fi
            sleep 1
        done
        if [[ "${m3d_ready}" -ne 1 ]]; then
            echo "[MAIN][ERROR] Metric-3D server failed health check at ${FLASHRUA_METRIC3D_URL}/health." >&2
            exit 1
        fi
    fi
fi

echo "[MAIN] start server, policy_server_port=${policy_server_port}"
_spawn_bg bash "${SERVER_SCRIPT}" \
    "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" \
    "${action_type}" "${seed}" "${policy_gpu_id}" "${policy_conda_env}" \
    "${policy_server_port}" "${policy_server_ip}"
SERVER_PID=$!
PIDS+=("${SERVER_PID}")

bash "${UTILS_DIR}/wait_for_policy_server.sh" "${policy_server_ip}" "${policy_server_port}" "${SERVER_PID}" "Policy server" 300

echo "[MAIN] start client, server=${policy_server_ip}:${policy_server_port}"
_spawn_bg bash "${CLIENT_SCRIPT}" \
    "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" \
    "${action_type}" "${seed}" "${env_gpu_id}" "${eval_env_conda_env}" \
    "${additional_info}" "${policy_server_port}" "${policy_server_ip}"
CLIENT_PID=$!
PIDS+=("${CLIENT_PID}")

set +e
wait "${CLIENT_PID}"
CLIENT_RC=$?
set -e
if [[ "${CLIENT_RC}" -ne 0 ]]; then
    echo "[MAIN] client exited with code ${CLIENT_RC}" >&2
    exit "${CLIENT_RC}"
fi

echo "[MAIN] eval finished"
