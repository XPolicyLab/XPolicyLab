#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
task=${1:?Pass one acceptance task name}
case "$task" in
    push_T|swap_T|sort_nesting_dolls_by_size) ;;
    *) echo "Unknown acceptance task: $task" >&2; exit 2 ;;
esac

policy=$(cd "$root/.." && pwd)
xpl=$(cd "$policy/../.." && pwd)
workspace=$(cd "$xpl/.." && pwd)
if [[ ! "$workspace/XPolicyLab" -ef "$xpl" ]]; then
    echo "Run this script from a workspace exposing this checkout as XPolicyLab/." >&2
    exit 2
fi
dojo=$(cd "${ROBODOJO_ROOT:-$workspace}" && pwd)
if [[ ! -f "$dojo/src/eval_client/main.py" ]]; then
    echo "Set ROBODOJO_ROOT to the RoboDojo checkout." >&2
    exit 2
fi
policy_python=$(command -v "${POLICY_PYTHON:-python}")
eval_python=$(command -v "${EVAL_PYTHON:-$policy_python}")
[[ "$policy_python" = /* ]] || policy_python="$PWD/$policy_python"
[[ "$eval_python" = /* ]] || eval_python="$PWD/$eval_python"
sim_gpu=${2:-0}
tag="rsi_nometa_${task}_n1_$(date -u +%Y%m%dT%H%M%SZ)_$$"
out="${HARNESS_RSI_RUN_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/xpolicylab/harness-rsi}"
mkdir -p "$out"
cd "$out"
out=$PWD
run="$out/runs/$tag"
log="$out/nometa_${task}_sim_n1.log"
mkdir -p "$run/tmp"
if [[ -e "$log" ]]; then
    mv "$log" "$run/previous.log"
fi
echo "Writing no-meta evaluation log to $log"
exec > "$log" 2>&1

export ROBODOJO_RUN_ID="$tag" HARNESS_RESULT_DIR="$run/policy"
export EVAL_ENV_TYPE=sim EVAL_NUM=1
export HARNESS_SAM3_URL="${HARNESS_SAM3_URL:-http://127.0.0.1:8810}"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y SETUPTOOLS_SCM_PRETEND_VERSION=0.8.0+robodojo
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TMPDIR="$run/tmp"
port=$("$policy_python" -c 'import socket; sock = socket.socket(); sock.bind(("127.0.0.1", 0)); print(sock.getsockname()[1])')
begin=$SECONDS
cleanup() {
    status=$?
    if [[ -n ${server_pid:-} ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    printf '\n[NOMETA] exit=%s wall_s=%s run=%s\n' "$status" "$((SECONDS - begin))" "$run"
}
trap cleanup EXIT
echo "[NOMETA] task=$task seed=0 EVAL_ENV_TYPE=$EVAL_ENV_TYPE EVAL_NUM=$EVAL_NUM sim_gpu=$sim_gpu tag=$tag"
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$workspace:$xpl${PYTHONPATH:+:$PYTHONPATH}" \
    PATH="$(dirname "$policy_python"):$PATH" "$policy_python" \
    -m XPolicyLab.policy.HarnessTree.rsi.rsi_overlay "$run/overlay" \
    --config_path "$policy/deploy.yml" --overrides "port=$port" host=127.0.0.1 bench_name=RoboDojo \
    "task_name=$task" "ckpt_name=$tag" env_cfg_type=arx_x5 seed=0 policy_name=HarnessTree action_type=joint &
server_pid=$!
bash "$xpl/utils/wait_for_policy_server.sh" 127.0.0.1 "$port" "$server_pid" "RSI policy server" 60

CUDA_VISIBLE_DEVICES="$sim_gpu" PYTHONPATH="$workspace:$dojo:$xpl${PYTHONPATH:+:$PYTHONPATH}" \
    PATH="$(dirname "$eval_python"):$PATH" "$eval_python" -u "$dojo/src/eval_client/main.py" \
    --task_name "$task" --env_cfg_type arx_x5 --num_envs 1 --enable_cameras --headless \
    --kit_args "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --/log/file=$run/kit.log" \
    --device_id "$sim_gpu" --policy_name HarnessTree --port "$port" --host 127.0.0.1 \
    --protocol ws --policy_server_url "ws://127.0.0.1:$port" \
    --additional_info "ckpt_name=$tag,action_type=joint" --seed 0
