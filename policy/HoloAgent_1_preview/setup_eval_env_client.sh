#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
env_gpu_id=${7}
eval_env_conda_env=${8}
additional_info=${9}
policy_server_port=${10}
policy_server_ip=${11:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[CLIENT] policy=${policy_name}, task=${task_name}, server=${policy_server_ip}:${policy_server_port}"

source "$UTILS_DIR/resolve_eval_env_type.sh"
mode=$(resolve_eval_env_type)
if [[ $eval_env_conda_env == /* && -x $eval_env_conda_env && -f $eval_env_conda_env ]]; then
    export PYTHONPATH="$BENCH_ROOT:$XPL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    if [[ $mode == debug ]]; then
        exec "$eval_env_conda_env" "$UTILS_DIR/debug_env_client.py" \
            --bench_name "$bench_name" --task_name "$task_name" --env_cfg_type "$env_cfg_type" \
            --action_type "$action_type" --policy_name "$policy_name" --eval_batch false \
            --host "$policy_server_ip" --port "$policy_server_port" --protocol ws
    fi
    [[ $mode == sim ]] || exit 2
    cd "$BENCH_ROOT"
    exec "$eval_env_conda_env" -m src.eval_client.main --headless --enable_cameras --num_envs 1 \
        --env_cfg_type "$env_cfg_type" --device_id "$env_gpu_id" --task_name "$task_name" \
        --seed "$seed" --policy_name "$policy_name" --port "$policy_server_port" \
        --host "$policy_server_ip" --protocol ws --additional_info "$additional_info" \
        --kit_args ' --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --/renderer/multiGpu/enabled=false'
fi

bash "${UTILS_DIR}/setup_env_client.sh" \
    "${UTILS_DIR}" \
    "${yaml_file}" \
    "${eval_env_conda_env}" \
    "${policy_server_port}" \
    "${bench_name}" \
    "${task_name}" \
    "${env_cfg_type}" \
    "${policy_name}" \
    "${additional_info}" \
    "${BENCH_ROOT}" \
    "${seed}" \
    "${env_gpu_id}" \
    "${policy_server_ip}"
