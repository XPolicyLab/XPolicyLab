#!/bin/bash
# GewuAI adapted the XPolicyLab demo to launch the debug or RoboTwin client.
set -euo pipefail
bench_name=$1
task_name=$2
env_cfg_type=$4
action_type=$5
seed=$6
env_gpu_id=$7
eval_env=$8
additional_info=$9
port=${10}
host=${11:-localhost}

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "$HERE/../.." && pwd)"
BENCH_ROOT="$(cd "$XPL_ROOT/.." && pwd)"
source "$HERE/environment.sh"
source "$XPL_ROOT/utils/resolve_eval_env_type.sh"
activate_environment "$eval_env"
export PYTHONPATH="$XPL_ROOT:$BENCH_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$env_gpu_id"
common=(--bench_name "$bench_name" --task_name "$task_name" --env_cfg_type "$env_cfg_type"
        --policy_name "$(basename "$HERE")" --protocol ws --host "$host" --port "$port" --eval_batch false)
case "$(resolve_eval_env_type)" in
    debug)
        echo "[CLIENT] debug DEBUG_OBS_ENCODED=${DEBUG_OBS_ENCODED:-0}"
        exec python "$XPL_ROOT/utils/debug_env_client.py" "${common[@]}" --action_type "$action_type"
        ;;
    sim)
        export ROBOTWIN2_SRC="$BENCH_ROOT"
        cd "$BENCH_ROOT"
        exec python "$HERE/sim.py" "${common[@]}" --root_dir "$BENCH_ROOT" \
            --device_id "$env_gpu_id" --additional_info "$additional_info" --seed "$seed"
        ;;
    *) echo "Supported environments are debug and sim" >&2; exit 1 ;;
esac
