#!/usr/bin/env bash
set -euo pipefail
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="$(cd "$policy_dir/../.." && pwd)"
robodojo_root="$(dirname "$xpl_root")"
export PYTHONPATH="$policy_dir/runtime:$robodojo_root:$xpl_root${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$7"
source "$policy_dir/activate_env.sh" "$8"
cd "$robodojo_root"

server=("$xpl_root/setup_policy_server.py")
config="${DISPROOF_RUA_DEPLOY:-}"
case "${EVAL_ENV_TYPE:-sim}" in
    sim) : "${config:?Run configure.py and export DISPROOF_RUA_DEPLOY first}" ;;
    debug)
        server=(-m XPolicyLab.policy.DisproofRUA.debug_smoke server)
        config="$policy_dir/deploy.yml"
        ;;
    *) echo "DisproofRUA supports RoboDojo sim and protocol debug only." >&2; exit 2 ;;
esac
exec python "${server[@]}" --config_path "$config"     --overrides "bench_name=$1" "task_name=$2" "ckpt_name=$3" "env_cfg_type=$4"     "action_type=$5" "seed=$6" "gpu_id=$7" "port=$9" "host=${10:-localhost}" "policy_name=DisproofRUA"
