#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
policy_gpu_id=${7}
policy_env=${8}          # the uv environment built by install.sh, default <RoboDojo root>/envs/HyperBrain-RSI
policy_server_port=${9}
policy_server_host=${10:-"localhost"}

# Run through XPolicyLab/policy/<name>/: paths are derived from that location.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"
python_bin="${policy_env}/bin/python"
[[ -x "${python_bin}" ]] || { echo "[SERVER] no python at ${python_bin}; run install.sh first" >&2; exit 1; }
# torch's CUDA libraries (the env's nvidia pip packages) ahead of any CUDA toolkit on the caller's
# LD_LIBRARY_PATH: libcublas from one CUDA release with libcublasLt from another fails at the first GEMM.
nv_libs=""
for dir in "${policy_env}"/lib/python3*/site-packages/nvidia/*/lib; do
    if [[ -d "${dir}" ]]; then nv_libs+="${dir}:"; fi
done

echo "[SERVER] policy=${policy_name}, task=${task_name}, policy_server_port=${policy_server_port}"

exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS=ignore::UserWarning \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    LD_LIBRARY_PATH="${nv_libs%:}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    "${python_bin}" "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${yaml_file}" \
        --overrides \
            port="${policy_server_port}" \
            host="${policy_server_host}" \
            bench_name="${bench_name}" \
            task_name="${task_name}" \
            ckpt_name="${ckpt_name}" \
            env_cfg_type="${env_cfg_type}" \
            seed="${seed}" \
            policy_name="${policy_name}" \
            action_type="${action_type}"
