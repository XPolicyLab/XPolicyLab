#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 10 || ${5} != joint ]]; then
    echo 'Usage: eval.sh BENCH TASK CHECKPOINT EMBODIMENT joint SEED POLICY_GPU ENV_GPU POLICY_ENV EVAL_ENV' >&2
    exit 2
fi
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
policy_name="$(basename "$script_dir")"
xpl_root="${XPOLICYLAB_ROOT:-$(cd "$script_dir/../.." && pwd)}"
port="$(bash "$xpl_root/utils/get_free_port.sh")"
host=127.0.0.1

bash "$script_dir/setup_eval_policy_server.sh" "${@:1:7}" "$9" "$port" "$host" &
server_pid=$!
cleanup() {
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT
bash "$xpl_root/utils/wait_for_policy_server.sh" "$host" "$port" "$server_pid" "$policy_name" 1200
bash "$script_dir/setup_eval_env_client.sh" "${@:1:6}" "$8" "${10}" \
    "ckpt_name=$3,action_type=joint" "$port" "$host"
echo "[MAIN] eval finished"
