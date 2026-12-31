#!/usr/bin/env bash
set -euo pipefail

root=$1 policy=$2 output=$3 task=$4 setting=$5 checkpoint=$6 config=$7
policy_env=$8 eval_env=$9 gpu=${10} port=${11} seed=${12}
start=${13} stop=${14} label=${15} extra_pythonpath=${16}
server_pid=""
cleanup() {
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT

[[ -x "$policy_env/bin/python" && -x "$eval_env/bin/python" ]] || { echo 'Conda env paths must contain bin/python' >&2; exit 2; }
[[ -f "$checkpoint" || -f "$checkpoint/native/mp_rank_00_model_states.pt" ]] || { echo 'Model weights missing' >&2; exit 2; }
export NOE_CONFIG_PATH="$config" NOE_CHECKPOINT_PATH="$checkpoint"
export NOE_EVAL_SEED_START="$start" NOE_EVAL_SEED_STOP="$stop" NOE_ROBOTWIN_ROOT="$root"
export PYTHONPATH="$extra_pythonpath:$root:$policy:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 EVAL_ENV_TYPE=sim
export ROBOTWIN_SUPPRESS_EVAL_CONFIG=1

bash "$policy/setup_eval_policy_server.sh" RoboTwin "$task" "$label" aloha_agilex ee "$seed" "$gpu" "$policy_env" "$port" localhost &
server_pid=$!
bash "$root/XPolicyLab/utils/wait_for_policy_server.sh" localhost "$port" "$server_pid" 'Policy server' 1200
export PATH="$eval_env/bin:$PATH" CUDA_VISIBLE_DEVICES="$gpu"
cd "$root"
if [[ "$setting" == random ]]; then
    task_config=demo_randomized
else
    task_config=demo_clean
fi
"$eval_env/bin/python" -u "$output/eval_policy_xpolicylab.py" \
    --bench_name RoboTwin --task_name "$task" --env_cfg_type aloha_agilex \
    --policy_name Noe-0-Preview --host localhost --port "$port" --protocol ws \
    --eval_batch false --root_dir "$root" --device_id "$gpu" \
    --additional_info "ckpt_name=$label,action_type=ee" \
    --seed "$seed" --task_config "$task_config" --test_num 100
echo '[MAIN] eval finished'
