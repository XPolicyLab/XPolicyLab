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

# RoboDojo v1.1 stores this label as one directory component. Keep the
# checkpoint path for loading, but use only its filename in the default label.
if [[ "$additional_info" == "ckpt_name=${ckpt_name},action_type=${action_type}" ]]; then
    label="$(basename -- "$ckpt_name")"
    label="$(printf '%s' "$label" | LC_ALL=C tr -c 'a-zA-Z0-9._-' '_')"
    additional_info="ckpt_name=${label},action_type=${action_type}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[CLIENT] policy=${policy_name}, task=${task_name}, server=${policy_server_ip}:${policy_server_port}"

# An absolute Python interpreter is also supported for prebuilt SDK environments.
if [[ "${eval_env_conda_env}" = /* && -x "${eval_env_conda_env}" && -f "${eval_env_conda_env}" ]]; then
    export PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
    case "${EVAL_ENV_TYPE:-sim}" in
        debug)
            exec "${eval_env_conda_env}" "${UTILS_DIR}/debug_env_client.py" --bench_name "${bench_name}" \
                --task_name "${task_name}" --env_cfg_type "${env_cfg_type}" --action_type "${action_type}" \
                --policy_name "${policy_name}" --port "${policy_server_port}" --host "${policy_server_ip}" \
                --protocol ws --eval_batch true
            ;;
        sim)
            export PATH="$(dirname "${eval_env_conda_env}"):${PATH}"
            exec bash "${BENCH_ROOT}/scripts/eval_policy.sh" --bench_name "${bench_name}" --root_dir "${BENCH_ROOT}" \
                --task_name "${task_name}" --env_cfg_type "${env_cfg_type}" --device_id "${env_gpu_id}" \
                --policy_name "${policy_name}" --port "${policy_server_port}" --host "${policy_server_ip}" \
                --eval_batch true --seed "${seed}" --protocol ws --additional_info "${additional_info}"
            ;;
        *) echo "Unsupported HWM0 evaluation mode: ${EVAL_ENV_TYPE}" >&2; exit 2 ;;
    esac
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
