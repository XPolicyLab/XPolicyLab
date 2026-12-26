#!/bin/bash
# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/setup_eval_policy_server.sh (which follows XPolicyLab's
# policy/demo_policy/setup_eval_policy_server.sh).
# Changes: the policy environment is a virtualenv directory or a Python binary (no tools/activate_env.sh);
# XPolicyLab's setup_policy_server.py is started in every mode (Q0-Preview starts its supervisor
# tools/policy_service.py outside debug mode); the InnerLoop tree is put on PYTHONPATH.
# XPolicyLab policy server for InnerLoop: bench task ckpt env_cfg action seed gpu policy_env port [host]
set -euo pipefail
bench_name=${1}; task_name=${2}; ckpt_name=${3}; env_cfg_type=${4}; action_type=${5}; seed=${6}
policy_gpu_id=${7}; policy_env=${8}; policy_server_port=${9}; policy_server_host=${10:-"localhost"}
[[ "$bench_name" == RoboDojo && "$env_cfg_type" == arx_x5 && "$action_type" == joint ]] || { echo 'Supported: RoboDojo / arx_x5 / joint' >&2; exit 2; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
# Where the package innerloop is: beside this script in the XPolicyLab layout (policy/InnerLoop/innerloop), two
# levels up when this directory is a link into the InnerLoop repository (robodojo/policy).
REAL_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
if [[ -f "${REAL_DIR}/innerloop/__init__.py" ]]; then TREE="${REAL_DIR}"; else TREE="$(cd "${REAL_DIR}/../.." && pwd)"; fi
policy_name="$(basename "${SCRIPT_DIR}")"
# <policy_env>: an environment directory (with bin/python) or a Python binary that has torch, cuRobo and
# XPolicyLab's own dependencies (websockets >= 14 among them): the policy environment of INSTALLATION.md.
# No fallback to another interpreter.
resolve_python() {
    local env="$1"
    if [[ -x "${env}/bin/python" ]]; then echo "${env}/bin/python"
    elif [[ -f "${env}" && -x "${env}" ]]; then echo "${env}"
    else echo "[SERVER] policy env not found: ${env}" >&2; return 1; fi
}
PYTHON="$(resolve_python "${policy_env}")"
echo "[SERVER] policy=${policy_name} task=${task_name} port=${policy_server_port} python=${PYTHON} tree=${TREE}"
exec env PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore::UserWarning \
    PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}:${TREE}${PYTHONPATH:+:${PYTHONPATH}}" \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    "${PYTHON}" "${XPL_ROOT}/setup_policy_server.py" --config_path "${SCRIPT_DIR}/deploy.yml" --overrides \
        port="${policy_server_port}" host="${policy_server_host}" bench_name="${bench_name}" task_name="${task_name}" \
        ckpt_name="${ckpt_name}" env_cfg_type="${env_cfg_type}" seed="${seed}" policy_name="${policy_name}" \
        action_type="${action_type}" gpu_id="${policy_gpu_id}"
