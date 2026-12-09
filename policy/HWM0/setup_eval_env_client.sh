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
if [[ "${bench_name}" != "RoboTwin" && "$additional_info" == "ckpt_name=${ckpt_name},action_type=${action_type}" ]]; then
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

if [[ "${bench_name}" == "RoboTwin" ]]; then
    if [[ "${eval_env_conda_env}" = /* && -x "${eval_env_conda_env}" && -f "${eval_env_conda_env}" ]]; then
        client_python="${eval_env_conda_env}"
    else
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate "${eval_env_conda_env}"
        client_python=python
    fi
    export PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
    export CUDA_VISIBLE_DEVICES="${env_gpu_id}"
    case "${EVAL_ENV_TYPE:-sim}" in
        debug)
            exec "${client_python}" "${UTILS_DIR}/debug_env_client.py" --bench_name RoboTwin \
                --task_name "${task_name}" --env_cfg_type "${env_cfg_type}" --action_type "${action_type}" \
                --policy_name "${policy_name}" --port "${policy_server_port}" --host "${policy_server_ip}" \
                --protocol ws --eval_batch false --eval_episode_num "${HWM0_TEST_EPISODES:-1}"
            ;;
        sim)
            # Delegate argument precedence, defaults, seeds and scoring to the SDK.
            # Local single-task shortcuts are not scheduler settings.
            args=(--bench_name RoboTwin --root_dir "${BENCH_ROOT}" --task_name "${task_name}"
                  --env_cfg_type "${env_cfg_type}" --policy_name "${policy_name}"
                  --port "${policy_server_port}" --host "${policy_server_ip}" --protocol ws
                  --device_id "${env_gpu_id}" --seed "${seed}" --additional_info "${additional_info}")
            if [[ -z "${ROBOTWIN_EVAL_ARGS_FILE:-}" ]]; then
                [[ -z "${HWM0_TASK_CONFIG:-}" ]] || args+=(--task_config "${HWM0_TASK_CONFIG}")
                [[ -z "${HWM0_TEST_EPISODES:-}" ]] || args+=(--test_num "${HWM0_TEST_EPISODES}")
                args+=(--eval_batch "${HWM0_EVAL_BATCH:-true}")
            fi
            # eval_policy.sh runs `python`; keep the caller's choice of interpreter.
            if [[ "${client_python}" = /* ]]; then
                export PATH="$(dirname "${client_python}"):${PATH}"
                if ! [[ "$(command -v python || :)" -ef "${client_python}" ]]; then
                    shim=$(mktemp -d)
                    trap 'rm -rf -- "$shim"' EXIT
                    export HWM0_SDK_PYTHON="${client_python}"
                    printf '%s\n' '#!/bin/sh' 'exec "$HWM0_SDK_PYTHON" "$@"' > "${shim}/python"
                    chmod +x "${shim}/python"
                    export PATH="${shim}:${PATH}"
                    bash "${BENCH_ROOT}/scripts/eval_policy.sh" "${args[@]}"
                    exit $?
                fi
            fi
            exec bash "${BENCH_ROOT}/scripts/eval_policy.sh" "${args[@]}"
            ;;
        *) echo "Unsupported RoboTwin evaluation mode: ${EVAL_ENV_TYPE}" >&2; exit 2 ;;
    esac
fi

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
