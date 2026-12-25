#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
policy_gpu_id=${7}
policy_conda_env=${8}
policy_server_port=${9}
policy_server_host=${10:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[SERVER] policy=${policy_name}, task=${task_name}, policy_server_port=${policy_server_port}"

# Support passing a Python executable, an env prefix directory, or a conda env name as arg 8!
if [[ -x "${policy_conda_env}" && -f "${policy_conda_env}" ]]; then
    POLICY_PY="${policy_conda_env}"
elif [[ -x "${policy_conda_env}/bin/python" ]]; then
    POLICY_PY="${policy_conda_env}/bin/python"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${policy_conda_env}"
    POLICY_PY="python"
fi

exec env     PYTHONWARNINGS=ignore::UserWarning     CUDA_VISIBLE_DEVICES="${policy_gpu_id}"     "${POLICY_PY}" "${XPL_ROOT}/setup_policy_server.py"         --config_path "${yaml_file}"         --overrides             port="${policy_server_port}"             host="${policy_server_host}"             bench_name="${bench_name}"             task_name="${task_name}"             ckpt_name="${ckpt_name}"             env_cfg_type="${env_cfg_type}"             seed="${seed}"             policy_name="${policy_name}"             action_type="${action_type}"
