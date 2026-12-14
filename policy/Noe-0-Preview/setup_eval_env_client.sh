#!/usr/bin/env bash
set -euo pipefail
bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
env_gpu_id=$7
eval_env_conda_env=$8
additional_info=$9
policy_server_port=${10}
policy_server_ip=${11:-localhost}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ "$(basename "$SCRIPT_DIR")" != "Noe-0-Preview" || ! -f "$XPL_ROOT/setup_policy_server.py" ]]; then
    echo "Place this adapter at XPolicyLab/policy/Noe-0-Preview before running this script." >&2
    exit 2
fi
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"
policy_name="$(basename "${SCRIPT_DIR}")"
if [[ -n "${NOE_SEED_DATABASE:-}" && -f "$BENCH_ROOT/script/eval_policy.py" ]]; then
    if [[ -x "$eval_env_conda_env/bin/python" ]]; then
        export PATH="$eval_env_conda_env/bin:$PATH"
    else
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate "$eval_env_conda_env"
    fi
    cd "$BENCH_ROOT"
    export PYTHONPATH="$SCRIPT_DIR:$BENCH_ROOT:$XPL_ROOT:${PYTHONPATH:-}"
    exec env CUDA_VISIBLE_DEVICES="$env_gpu_id" python -u "$SCRIPT_DIR/tools/native_seed_worker.py" \
        --config policy/Your_Policy/deploy_policy.yml --overrides --task_name "$task_name" \
        --task_config "$ROBOTWIN_TASK_CONFIG" --ckpt_setting "$ckpt_name" --seed "$seed" \
        --policy_name native_6e75b8b --host "$policy_server_ip" --port "$policy_server_port"
fi
exec env CUDA_VISIBLE_DEVICES="$env_gpu_id" bash "${UTILS_DIR}/setup_env_client.sh" \
    "$UTILS_DIR" "${SCRIPT_DIR}/deploy.yml" "$eval_env_conda_env" "$policy_server_port" \
    "$bench_name" "$task_name" "$env_cfg_type" "$policy_name" "$additional_info" \
    "$BENCH_ROOT" "$seed" "$env_gpu_id" "$policy_server_ip"
