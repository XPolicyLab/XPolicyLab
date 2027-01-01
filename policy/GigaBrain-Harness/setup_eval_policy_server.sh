#!/bin/bash
# Policy server of GigaBrain-Harness (XPolicyLab ws).  Run by RoboDojo with this directory as CWD.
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

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="$(cd "${here}/../.." && pwd)"
bench_root="$(cd "${xpl_root}/.." && pwd)"
policy_name="$(basename "${here}")"

echo "[GigaBrain-Harness server] task=${task_name} seed=${seed} port=${policy_server_port}"

# <policy_env>: a conda environment (name or prefix path) or a virtualenv directory (install.sh takes either)
if [[ -x "${policy_conda_env}/bin/python" && ! -d "${policy_conda_env}/conda-meta" ]]; then
    export VIRTUAL_ENV="${policy_conda_env}" PATH="${policy_conda_env}/bin:${PATH}"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${policy_conda_env}"
fi

# the policy server starts its own SAM3 service on this GPU (RAASC/server/sam3_service.py, unless gigabrain_raasc.env
# or deploy.yml names a running one); the policy itself computes nothing on the GPU
exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="${bench_root}${PYTHONPATH:+:${PYTHONPATH}}" \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    python "${xpl_root}/setup_policy_server.py" \
        --config_path "${here}/deploy.yml" \
        --overrides \
            port="${policy_server_port}" \
            host="${policy_server_host}" \
            bench_name="${bench_name}" \
            task_name="${task_name}" \
            ckpt_name="${ckpt_name}" \
            env_cfg_type="${env_cfg_type}" \
            seed="${seed}" \
            policy_name="${policy_name}" \
            action_type="${action_type}" \
            gpu_id="${policy_gpu_id}"
