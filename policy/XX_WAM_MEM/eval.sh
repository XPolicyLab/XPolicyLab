#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/paths.sh"
if [[ $# != 10 ]]; then
    echo "Usage: $0 RoboDojo TASK s020000 arx_x5 ee SEED POLICY_GPU CLIENT_GPU POLICY_ENV CLIENT_ENV" >&2
    exit 2
fi
port="$(bash "$xpl_root/utils/get_free_port.sh")"
bash "$policy_dir/setup_eval_policy_server.sh" "${@:1:7}" "$9" "$port" &
server_pid=$!
cleanup() {
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT
bash "$xpl_root/utils/wait_for_policy_server.sh" localhost "$port" "$server_pid" "EffectWAM" 1200
bash "$policy_dir/setup_eval_env_client.sh" "${@:1:6}" "$8" "${10}" "ckpt_name=$3,action_type=$5" "$port"
echo '[MAIN] eval finished'
