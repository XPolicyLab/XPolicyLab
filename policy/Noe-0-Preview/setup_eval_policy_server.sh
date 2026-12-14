#!/usr/bin/env bash
set -euo pipefail
bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
policy_conda_env=$8
policy_server_port=$9
policy_server_host=${10:-localhost}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ "$(basename "$SCRIPT_DIR")" != "Noe-0-Preview" || ! -f "$XPL_ROOT/setup_policy_server.py" ]]; then
    echo "Place this adapter at XPolicyLab/policy/Noe-0-Preview before running this script." >&2
    exit 2
fi
policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${SCRIPT_DIR}/deploy.yml"
if [[ -x "$policy_conda_env/bin/python" ]]; then
    export PATH="$policy_conda_env/bin:$PATH"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$policy_conda_env"
fi
overrides=(
    "port=${policy_server_port}" "host=${policy_server_host}" "bench_name=${bench_name}"
    "task_name=${task_name}" "ckpt_name=${ckpt_name}" "env_cfg_type=${env_cfg_type}"
    "seed=${seed}" "policy_name=${policy_name}" "action_type=${action_type}"
)
if [[ -n "${NOE_CHECKPOINT_PATH:-}" ]]; then
    overrides+=("checkpoint_path=${NOE_CHECKPOINT_PATH}")
fi
if [[ -n "${NOE_CONFIG_PATH:-}" ]]; then
    overrides+=("config_path=${NOE_CONFIG_PATH}")
fi
exec env PYTHONWARNINGS=ignore::UserWarning PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="$policy_gpu_id" \
    python -u "${XPL_ROOT}/setup_policy_server.py" --config_path "$yaml_file" --overrides "${overrides[@]}"
