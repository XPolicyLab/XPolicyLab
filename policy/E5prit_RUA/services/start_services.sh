#!/bin/bash
# Single-machine 8x4090 launcher for E5prit_RUA local perception and 4D-WAM services.
# Usage: bash start_services.sh {start|stop|status}
set -euo pipefail

SVC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POLICY_DIR="$(cd "${SVC_DIR}/.." && pwd)"
DEFAULT_WEIGHTS_DIR="${WEIGHTS_DIR:-${POLICY_DIR}/weights}"
ACTION="${1:-status}"

SAM3_GPU="${SAM3_GPU:-0}"
MOGE3_GPU="${MOGE3_GPU:-1}"
WAM4D_GPU="${WAM4D_GPU:-2}"

SAM3_PORT="${SAM3_PORT:-8035}"
MOGE3_PORT="${MOGE3_PORT:-8034}"
WAM4D_PORT="${WAM4D_PORT:-8036}"

SAM3_PYTHON="${SAM3_PYTHON:-python3}"
MOGE3_PYTHON="${MOGE3_PYTHON:-python3}"
WAM4D_PYTHON="${WAM4D_PYTHON:-python3}"

SERVICE_LOG_DIR="${SERVICE_LOG_DIR:-${TMPDIR:-/tmp}/e5prit_rua_services}"
PID_DIR="${SERVICE_LOG_DIR}/pids"
mkdir -p "${SERVICE_LOG_DIR}" "${PID_DIR}"

start_one() {
    local name="$1"
    local gpu="$2"
    shift 2
    local pid_file="${PID_DIR}/${name}.pid"
    local log_file="${SERVICE_LOG_DIR}/${name}.log"
    if [[ -f "${pid_file}" ]] && kill -0 "$(cat "${pid_file}")" 2>/dev/null; then
        echo "[SERVICES] ${name} already running (PID=$(cat "${pid_file}"))"
        return 0
    fi
    echo "[SERVICES] starting ${name} on GPU=${gpu}, log=${log_file}"
    CUDA_VISIBLE_DEVICES="${gpu}" nohup "$@" >"${log_file}" 2>&1 &
    echo "$!" >"${pid_file}"
}

stop_one() {
    local name="$1"
    local pid_file="${PID_DIR}/${name}.pid"
    if [[ -f "${pid_file}" ]]; then
        local pid
        pid="$(cat "${pid_file}")"
        if kill -0 "${pid}" 2>/dev/null; then
            echo "[SERVICES] stopping ${name} (PID=${pid})"
            kill "${pid}" 2>/dev/null || true
            for _ in $(seq 1 20); do
                if ! kill -0 "${pid}" 2>/dev/null; then
                    break
                fi
                sleep 0.25
            done
        fi
        rm -f "${pid_file}"
    else
        echo "[SERVICES] ${name} not running"
    fi
}

status_one() {
    local name="$1"
    local pid_file="${PID_DIR}/${name}.pid"
    if [[ -f "${pid_file}" ]] && kill -0 "$(cat "${pid_file}")" 2>/dev/null; then
        echo "[SERVICES] ${name}: running (PID=$(cat "${pid_file}"))"
    else
        echo "[SERVICES] ${name}: stopped"
    fi
}

case "${ACTION}" in
    start)
        if [[ -z "${SAM3_CHECKPOINT:-}" ]]; then
            if [[ -f "${DEFAULT_WEIGHTS_DIR}/sam3/sam3.1_multiplex.pt" ]]; then
                SAM3_CHECKPOINT="${DEFAULT_WEIGHTS_DIR}/sam3/sam3.1_multiplex.pt"
            elif [[ -f "${DEFAULT_WEIGHTS_DIR}/sam3/sam3.pt" ]]; then
                SAM3_CHECKPOINT="${DEFAULT_WEIGHTS_DIR}/sam3/sam3.pt"
            fi
        fi
        if [[ -z "${MOGE_CHECKPOINT:-}" && -f "${DEFAULT_WEIGHTS_DIR}/moge3/model.pt" ]]; then
            MOGE_CHECKPOINT="${DEFAULT_WEIGHTS_DIR}/moge3/model.pt"
        fi
        if [[ -z "${WAM4D_ROOT:-}" && -d "${DEFAULT_WEIGHTS_DIR}/wam4d" ]]; then
            WAM4D_ROOT="${DEFAULT_WEIGHTS_DIR}/wam4d"
        fi
        if [[ -z "${SAM3_CHECKPOINT:-}" || ! -f "${SAM3_CHECKPOINT}" || -z "${MOGE_CHECKPOINT:-}" || ! -f "${MOGE_CHECKPOINT}" || -z "${WAM4D_ROOT:-}" || ! -d "${WAM4D_ROOT}" ]]; then
            echo "Set SAM3_CHECKPOINT, MOGE_CHECKPOINT, and WAM4D_ROOT (or download into ${DEFAULT_WEIGHTS_DIR} via: bash download_checkpoint.sh ./weights)." >&2
            exit 2
        fi
        sam3_args=(
            "${SAM3_PYTHON}" "${SVC_DIR}/sam3_service.py"
            "--port" "${SAM3_PORT}"
            "--backend" "${SAM3_BACKEND:-auto}"
            "--checkpoint" "${SAM3_CHECKPOINT}"
        )
        if [[ -n "${SAM3_REPO:-}" ]]; then
            sam3_args+=("--sam3-repo" "${SAM3_REPO}")
        fi
        if [[ -n "${SAM3_TEMP_ROOT:-}" ]]; then
            sam3_args+=("--temp-root" "${SAM3_TEMP_ROOT}")
        fi
        if [[ -n "${SAM3_EXPECTED_SHA256:-}" ]]; then
            sam3_args+=("--expected-sha256" "${SAM3_EXPECTED_SHA256}")
        fi
        if [[ "${SKIP_SHA256:-0}" == "1" ]]; then
            sam3_args+=("--skip-sha256")
        fi
        moge_args=("${MOGE3_PYTHON}" "${SVC_DIR}/moge3_service.py" "--port" "${MOGE3_PORT}" "--checkpoint" "${MOGE_CHECKPOINT}")
        if [[ -n "${MOGE_SRC:-}" ]]; then
            moge_args+=("--moge-src" "${MOGE_SRC}")
        fi
        if [[ -n "${MOGE_EXPECTED_SHA256:-}" ]]; then
            moge_args+=("--expected-sha256" "${MOGE_EXPECTED_SHA256}")
        fi
        if [[ "${SKIP_SHA256:-0}" == "1" ]]; then
            moge_args+=("--skip-sha256")
        fi
        wam_args=("${WAM4D_PYTHON}" "${SVC_DIR}/wam4d_service.py" "--port" "${WAM4D_PORT}" "--wam-root" "${WAM4D_ROOT}")
        if [[ -n "${WAM4D_EXPECTED_GAE4D_SHA256:-}" ]]; then
            wam_args+=("--expected-gae4d-sha256" "${WAM4D_EXPECTED_GAE4D_SHA256}")
        fi
        if [[ -n "${WAM4D_EXPECTED_PHYSBRAIN_SHA256:-}" ]]; then
            wam_args+=("--expected-physbrain-sha256" "${WAM4D_EXPECTED_PHYSBRAIN_SHA256}")
        fi
        if [[ -n "${WAM4D_EXPECTED_WAM4D_SHA256:-}" ]]; then
            wam_args+=("--expected-wam4d-sha256" "${WAM4D_EXPECTED_WAM4D_SHA256}")
        fi
        if [[ "${SKIP_SHA256:-0}" == "1" ]]; then
            wam_args+=("--skip-sha256")
        fi
        start_one "sam3" "${SAM3_GPU}" "${sam3_args[@]}"
        start_one "moge3" "${MOGE3_GPU}" "${moge_args[@]}"
        start_one "wam4d" "${WAM4D_GPU}" "${wam_args[@]}"
        ;;
    stop)
        stop_one "wam4d"
        stop_one "moge3"
        stop_one "sam3"
        ;;
    status)
        status_one "sam3"
        status_one "moge3"
        status_one "wam4d"
        ;;
    *)
        echo "Usage: $0 {start|stop|status}" >&2
        exit 2
        ;;
esac
