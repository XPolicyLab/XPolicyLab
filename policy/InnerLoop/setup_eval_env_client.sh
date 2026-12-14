#!/bin/bash
# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/setup_eval_env_client.sh (which follows XPolicyLab's
# policy/demo_policy/setup_eval_env_client.sh).
# Changes: the evaluation environment is a virtualenv directory, a Python binary or a conda environment; the debug
# client and RoboDojo's scripts/eval_policy.sh are called directly, as XPolicyLab's utils/setup_env_client.sh and
# utils/run_sim_env_client.sh call them.
# RoboDojo's official client for InnerLoop: bench task ckpt env_cfg action seed gpu eval_env additional_info port [ip]
set -euo pipefail
bench_name=${1}; task_name=${2}; ckpt_name=${3}; env_cfg_type=${4}; action_type=${5}; seed=${6}
env_gpu_id=${7}; eval_env=${8}; additional_info=${9}; policy_server_port=${10}; policy_server_ip=${11:-"localhost"}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"
policy_name="$(basename "${SCRIPT_DIR}")"
resolve_python() {
    local env="$1"
    if [[ -x "${env}/bin/python" ]]; then echo "${env}/bin/python"
    elif [[ -f "${env}" && -x "${env}" ]]; then echo "${env}"
    elif command -v conda >/dev/null 2>&1; then
        source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "${env}"; command -v python
    else echo "[CLIENT] eval env not found: ${env}" >&2; return 1; fi
}
PYTHON="$(resolve_python "${eval_env}")"
export PATH="$(dirname "${PYTHON}"):${PATH}"
source "${UTILS_DIR}/resolve_eval_env_type.sh"
eval_env_mode="$(resolve_eval_env_type)" || exit 1
echo "[CLIENT] policy=${policy_name} task=${task_name} server=${policy_server_ip}:${policy_server_port} mode=${eval_env_mode}"
if [[ "${eval_env_mode}" == "debug" ]]; then
    PYTHONPATH="${BENCH_ROOT}/XPolicyLab:${BENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON}" "${UTILS_DIR}/debug_env_client.py" --bench_name "${bench_name}" --task_name "${task_name}" \
        --env_cfg_type "${env_cfg_type}" --action_type "${action_type}" --policy_name "${policy_name}" --protocol ws \
        --host "${policy_server_ip}" --port "${policy_server_port}" --eval_batch false
elif [[ "${eval_env_mode}" == "sim" ]]; then
    bash "${BENCH_ROOT}/scripts/eval_policy.sh" --task_name "${task_name}" --env_cfg_type "${env_cfg_type}" \
        --policy_name "${policy_name}" --host "${policy_server_ip}" --port "${policy_server_port}" --protocol ws \
        --eval_batch false --root_dir "${BENCH_ROOT}" --device_id "${env_gpu_id}" \
        --additional_info "${additional_info}" --seed "${seed}"
else
    echo "[CLIENT] ${policy_name} has no ${eval_env_mode} client" >&2; exit 1
fi
