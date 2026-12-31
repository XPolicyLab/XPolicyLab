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
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[SERVER] policy=${policy_name}, task=${task_name}, policy_server_port=${policy_server_port}"

if [[ -x "${policy_conda_env}" ]]; then
    POLICY_PYTHON="${policy_conda_env}"
elif [[ "${policy_conda_env}" == "system" ]]; then
    POLICY_PYTHON="${RUNWU_PYTHON:-python3}"
else
    # shellcheck disable=SC1090
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${policy_conda_env}"
    POLICY_PYTHON="${RUNWU_PYTHON:-python}"
fi

EXTRA_PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}"
if [[ -n "${RUNWU_ATOMWAM_REPO:-}" ]]; then
    EXTRA_PYTHONPATH="${RUNWU_ATOMWAM_REPO}:${EXTRA_PYTHONPATH}"
fi
export PYTHONPATH="${EXTRA_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"

# Run WAM policy server on one >=32 GB GPU (if a comma list is passed, use the first GPU).
wam_gpu_id="${policy_gpu_id%%,*}"

WAM_PID=""
cleanup() {
    if [[ -n "${WAM_PID}" ]] && kill -0 "${WAM_PID}" 2>/dev/null; then
        echo "[SERVER] stopping WAM policy server (PID=${WAM_PID})"
        kill "${WAM_PID}" 2>/dev/null || true
        wait "${WAM_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

overrides=(
    "port=${policy_server_port}"
    "host=${policy_server_host}"
    "bench_name=${bench_name}"
    "task_name=${task_name}"
    "ckpt_name=${ckpt_name}"
    "env_cfg_type=${env_cfg_type}"
    "seed=${seed}"
    "policy_name=${policy_name}"
    "action_type=${action_type}"
)

echo "[SERVER] starting Runwu_AtomWAM policy server on GPU=${wam_gpu_id}, port=${policy_server_port}"
env PYTHONWARNINGS=ignore::UserWarning \
    CUDA_VISIBLE_DEVICES="${wam_gpu_id}" \
    "${POLICY_PYTHON}" -u "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${yaml_file}" \
        --overrides "${overrides[@]}" &
WAM_PID=$!

wait "${WAM_PID}"
