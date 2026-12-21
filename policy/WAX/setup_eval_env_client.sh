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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[CLIENT] policy=${policy_name}, task=${task_name}, server=${policy_server_ip}:${policy_server_port}"

export PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ "${eval_env_conda_env}" == "-" ]]; then
    source "${UTILS_DIR}/resolve_eval_env_type.sh"
    case "$(resolve_eval_env_type)" in
        debug)
            exec python "${UTILS_DIR}/debug_env_client.py" \
                --bench_name "${bench_name}" --task_name "${task_name}" --env_cfg_type "${env_cfg_type}" \
                --policy_name "${policy_name}" --action_type "${action_type}" --protocol ws \
                --host "${policy_server_ip}" --port "${policy_server_port}" --eval_batch true
            ;;
        sim)
            cd "${BENCH_ROOT}"
            exec bash scripts/eval_policy.sh \
                --bench_name "${bench_name}" --task_name "${task_name}" --env_cfg_type "${env_cfg_type}" \
                --policy_name "${policy_name}" --protocol ws --host "${policy_server_ip}" --port "${policy_server_port}" \
                --eval_batch true --device_id "${env_gpu_id}" --root_dir "${BENCH_ROOT}" \
                --seed "${seed}" --additional_info "${additional_info}"
            ;;
        *) echo "WAX supports EVAL_ENV_TYPE=sim or debug" >&2; exit 2 ;;
    esac
fi

exec bash "${UTILS_DIR}/setup_env_client.sh" \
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
