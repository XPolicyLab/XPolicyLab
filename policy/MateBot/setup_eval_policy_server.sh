#!/usr/bin/env bash
# Start the MateBot bridge policy server (debug or real endpoint).
set -euo pipefail
export MATEBOT_DRIVER="${MATEBOT_DRIVER:-astra}"
[[ $# -ge 9 ]] || { echo 'Expected the standard XPolicyLab server arguments: bench task ckpt env_cfg action seed policy_gpu policy_env port [host]' >&2; exit 2; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
POLICY_NAME="$(basename "${SCRIPT_DIR}")"

policy_gpu_id=${7}
policy_conda_env=${8}
policy_server_port=${9}
policy_server_host=${10:-localhost}

# Best-effort activation of the named policy env when conda is available.
if [[ -n "${policy_conda_env}" ]] && command -v conda >/dev/null 2>&1; then
    conda_base="$(conda info --base 2>/dev/null)" || conda_base=""
    if [[ -n "${conda_base}" && -f "${conda_base}/etc/profile.d/conda.sh" ]]; then
        # shellcheck disable=SC1090
        source "${conda_base}/etc/profile.d/conda.sh"
        conda activate "${policy_conda_env}" 2>/dev/null || true
    fi
fi

# Absolute prefix (venv/conda path) wins over a conda name.
if [[ -x "${policy_conda_env}/bin/python" ]]; then
    export PATH="${policy_conda_env}/bin:${PATH}"
fi

export PYTHONPATH="${XPL_ROOT}/..:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
if [[ -n "${policy_gpu_id}" ]]; then
    export CUDA_VISIBLE_DEVICES="${policy_gpu_id}"
fi

# shellcheck source=XPolicyLab/utils/resolve_eval_env_type.sh
source "${XPL_ROOT}/utils/resolve_eval_env_type.sh"
mode="$(resolve_eval_env_type)"
echo "[SERVER] policy=${POLICY_NAME} mode=${mode} bridge=${MATEBOT_BRIDGE_DIR:-default}"

# Debug and simulation both use the shared WebSocket policy server.
exec python "${XPL_ROOT}/setup_policy_server.py" --config_path "${SCRIPT_DIR}/deploy.yml" --overrides \
    "port=${policy_server_port}" "host=${policy_server_host}" \
    "bench_name=$1" "task_name=$2" "ckpt_name=$3" \
    "env_cfg_type=$4" "action_type=$5" "seed=$6" "policy_name=${POLICY_NAME}"
