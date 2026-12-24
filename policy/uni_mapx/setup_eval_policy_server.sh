#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
policy_gpu_id=${7}
policy_env=${8}
policy_server_port=${9}
policy_server_host=${10:-"127.0.0.1"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

source "$SCRIPT_DIR/runtime.sh"
check_uni_mapx_runtime

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

if [[ -x "${policy_env}/bin/python" ]]; then
    PY_BIN="${policy_env}/bin/python"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${policy_env}"
    PY_BIN="python"
fi

exec env \
    PYTHONWARNINGS=ignore::UserWarning \
    XINGHAN_ENV_IDX="${policy_gpu_id}" \
    ROBODOJO_ROOT="${ROBODOJO_ROOT:-$(dirname "$XPL_ROOT")}" \
    PYTHONPATH="${UNI_MAPX_ROOT}/policy:$(dirname "$XPL_ROOT"):${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PY_BIN}" "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${yaml_file}" \
        --overrides \
            port="${policy_server_port}" \
            host="${policy_server_host}" \
            bench_name="${bench_name}" \
            task_name="${task_name}" \
            ckpt_name="${ckpt_name}" \
            env_cfg_type="${env_cfg_type}" \
            seed="${seed}" \
            gpu_id="${policy_gpu_id}" \
            policy_name="${policy_name}" \
            action_type="${action_type}"
