#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
# Argument 3 is already represented in additional_info.
env_cfg_type=${4}
action_type=${5}
seed=${6}
env_gpu_id=${7}
eval_env=${8}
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

unset PYTHONPATH

# The shared launchers activate Conda. A standalone venv can invoke the same
# benchmark and debug clients directly.
if [[ -x "${eval_env}/bin/python" ]]; then
    bin_dir="$(cd "${eval_env}/bin" && pwd)"
    export PATH="${bin_dir}:${PATH}"
    # shellcheck disable=SC1091
    source "${UTILS_DIR}/resolve_eval_env_type.sh"
    mode="$(resolve_eval_env_type)"
    metadata="$(python - "${yaml_file}" <<'PYTHON'
import sys
import yaml

with open(sys.argv[1]) as stream:
    config = yaml.safe_load(stream)
print(str(config["eval_batch"]).lower(), config["protocol"])
PYTHON
)"
    read -r batch protocol <<< "${metadata}"
    common_args=(
        --bench_name "${bench_name}" --task_name "${task_name}"
        --env_cfg_type "${env_cfg_type}" --policy_name "${policy_name}"
        --protocol "${protocol}" --eval_batch "${batch}"
        --host "${policy_server_ip}" --port "${policy_server_port}"
    )
    if [[ "${mode}" == debug ]]; then
        exec python "${UTILS_DIR}/debug_env_client.py" "${common_args[@]}" --action_type "${action_type}"
    elif [[ "${mode}" == sim ]]; then
        exec bash "${BENCH_ROOT}/scripts/eval_policy.sh" "${common_args[@]}" \
            --device_id "${env_gpu_id}" --additional_info "${additional_info}" \
            --seed "${seed}" --root_dir "${BENCH_ROOT}"
    fi
    echo "[CLIENT] Unsupported evaluation mode: ${mode}" >&2
    exit 1
fi

exec bash "${UTILS_DIR}/setup_env_client.sh" \
    "${UTILS_DIR}" \
    "${yaml_file}" \
    "${eval_env}" \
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
