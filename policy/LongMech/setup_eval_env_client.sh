#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 10 || ${5} != joint ]]; then
    echo 'Expected XPolicyLab environment-client arguments with action_type=joint.' >&2
    exit 2
fi
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
policy_name="$(basename "$script_dir")"
xpl_root="${XPOLICYLAB_ROOT:-$(cd "$script_dir/../.." && pwd)}"
profile="${LONGMECH_DEPLOY_CONFIG:-$script_dir/deploy.yml}"

if [[ "${EVAL_ENV_TYPE:-}" == debug && "$8" == current ]]; then
    export PYTHONPATH="$(dirname "$xpl_root"):$xpl_root${PYTHONPATH:+:$PYTHONPATH}"
    exec python "$xpl_root/utils/debug_env_client.py" \
        --bench_name "$1" --task_name "$2" --env_cfg_type "$4" --policy_name "$policy_name" \
        --protocol ws --host "${11:-127.0.0.1}" --port "${10}" --eval_batch false \
        --eval_episode_num "${LONGMECH_DEBUG_EPISODES:-1}"
fi
exec bash "$xpl_root/utils/setup_env_client.sh" \
    "$xpl_root/utils" "$profile" "$8" "${10}" "$1" "$2" "$4" "$policy_name" "$9" \
    "$(dirname "$xpl_root")" "$6" "$7" "${11:-127.0.0.1}" ws
