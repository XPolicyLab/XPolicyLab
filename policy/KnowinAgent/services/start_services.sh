#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

gpu=${1:-0}
KNOWIN_AGENT_DEPTH_MODE=$(python3 service_identity.py)
export KNOWIN_AGENT_DEPTH_MODE
depth_url=${KNOWIN_AGENT_DEPTH_URL:-http://127.0.0.1:8034}
sam_url=${KNOWIN_AGENT_SAM3_URL:-http://127.0.0.1:8035}
log_dir=${KNOWIN_AGENT_SERVICE_LOG_DIR:-${TMPDIR:-/tmp}/knowin-agent-services}
mkdir -p "$log_dir"

start_local() {
    local url=$1 health=$2 python=$3 app=$4 log=$5
    if curl -fsS --max-time 2 "$url$health" >/dev/null 2>&1; then
        return
    fi
    [[ "$url" =~ ^http://(127\.0\.0\.1|localhost):([0-9]+)$ ]] || {
        echo "Configured service unavailable: $url" >&2
        return 1
    }
    local port=${BASH_REMATCH[2]}
    CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 nohup "$python" -m uvicorn "$app" \
        --host 127.0.0.1 --port "$port" >"$log" 2>&1 </dev/null &
    local pid=$!
    local deadline=$((SECONDS + ${KNOWIN_AGENT_SERVICE_TIMEOUT:-900}))
    until curl -fsS --max-time 2 "$url$health" >/dev/null 2>&1; do
        if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
            echo "Service startup failed ($app); see $log" >&2
            return 1
        fi
        sleep 1
    done
}

moge_default=.venv-moge3/bin/python
sam_default=.venv-sam3/bin/python
[[ -n "${KNOWIN_AGENT_DEPTH_DIR:-}" ]] && moge_default="$KNOWIN_AGENT_DEPTH_DIR/.venv/bin/python"
[[ -n "${KNOWIN_AGENT_SAM3_DIR:-}" ]] && sam_default="$KNOWIN_AGENT_SAM3_DIR/.venv/bin/python"

verify_python=${SAM3_PYTHON:-$sam_default}
if [[ "${KNOWIN_AGENT_DEPTH_MODE:-service}" != "none" ]]; then
    verify_python=${MOGE_PYTHON:-$moge_default}
    start_local "$depth_url" /health "$verify_python" moge3_service:app "$log_dir/depth.log"
fi
start_local "$sam_url" /health/ready "${SAM3_PYTHON:-$sam_default}" sam3_service:app "$log_dir/sam3.log"
"${KNOWIN_AGENT_VERIFY_PYTHON:-$verify_python}" verify_services.py
