# Shared launcher functions for the MevoY-WAM policy entry points.
# Each caller sets POLICY_DIR to the directory containing its deploy.yml.
XPL_ROOT="$(cd "${POLICY_DIR}/../.." && pwd)"
BENCH_ROOT="$(dirname "${XPL_ROOT}")"
UTILS_DIR="${XPL_ROOT}/utils"
POLICY_NAME="$(basename "${POLICY_DIR}")"

mevoy_check_args() {
    local expected_bench=$1 bench=$2 robot=$3 action=$4
    if [[ "${bench}" != "${expected_bench}" || "${action}" != ee ]]; then
        echo "${POLICY_NAME} requires bench_name=${expected_bench} and action_type=ee." >&2
        return 2
    fi
    case "${bench}:${robot}" in
        RoboTwin:aloha_agilex|RoboDojo:arx_x5|RoboDojo_real:arx_x5|RoboDojo_real:piper|RoboDojo_real:piper_x) ;;
        *) echo "Unsupported embodiment for ${bench}: ${robot}" >&2; return 2 ;;
    esac
}

mevoy_check_client_mode() {
    case "$1:${EVAL_ENV_TYPE:-}" in
        *:debug|RoboTwin:|RoboTwin:sim|RoboDojo:|RoboDojo:sim) ;;
        RoboDojo_real:real|RoboDojo_real:real_world)
            if [[ -z "${BASE_CFG:-}" || ! -f "${BASE_CFG}" ]]; then
                echo "Set BASE_CFG to the evaluator-supplied station configuration." >&2
                return 2
            fi
            if [[ ! -f "${BENCH_ROOT}/src/task_env/real_env_client.py" ]]; then
                echo "The RoboDojo Real client is missing next to XPolicyLab." >&2
                return 2
            fi
            ;;
        RoboDojo_real:*) echo "Set EVAL_ENV_TYPE to debug or real for RoboDojo Real." >&2; return 2 ;;
        *) echo "Set EVAL_ENV_TYPE to debug or sim for $1." >&2; return 2 ;;
    esac
}

mevoy_eval() {
    local expected_bench=$1
    shift
    if [[ $# -ne 10 ]]; then
        echo "Usage: $0 BENCH TASK CHECKPOINT EMBODIMENT ACTION SEED POLICY_GPU ENV_GPU POLICY_ENV EVAL_ENV" >&2
        return 2
    fi
    local -a run_args=("${@:1:6}")
    local bench=$1 ckpt=$3 action=$5 policy_gpu=$7 env_gpu=$8 policy_env=$9 eval_env=${10}
    local additional_info="ckpt_name=${ckpt},action_type=${action}"
    local host=localhost port server_pid split

    mevoy_check_args "${expected_bench}" "${bench}" "$4" "${action}"
    mevoy_check_client_mode "${bench}"

    if [[ "${bench}" == RoboTwin ]]; then
        split=${ROBOTWIN_SPLIT:-demo_clean}
        case "${split}" in
            demo_clean|demo_randomized) ;;
            *) echo "Unknown RoboTwin split: ${split}" >&2; return 2 ;;
        esac
        additional_info+=",task_config=${split},instruction_type=unseen"
        if [[ -n "${ROBOTWIN_EPISODES:-}" ]]; then
            if [[ ! "${ROBOTWIN_EPISODES}" =~ ^[1-9][0-9]*$ ]]; then
                echo "ROBOTWIN_EPISODES must be a positive episode count." >&2
                return 2
            fi
            additional_info+=",test_num=${ROBOTWIN_EPISODES}"
        fi
    elif [[ "${bench}" == RoboDojo_real ]]; then
        host=127.0.0.1
    fi

    port=$(bash "${UTILS_DIR}/get_free_port.sh")
    echo "[MAIN] start server, policy_server_port=${port}"
    bash "${POLICY_DIR}/setup_eval_policy_server.sh" "${run_args[@]}" "${policy_gpu}" "${policy_env}" "${port}" "${host}" &
    server_pid=$!
    trap "kill ${server_pid} 2>/dev/null || true; wait ${server_pid} 2>/dev/null || true" EXIT

    bash "${UTILS_DIR}/wait_for_policy_server.sh" "${host}" "${port}" "${server_pid}" "Policy server" 1200
    echo "[MAIN] start client, server=${host}:${port}"
    bash "${POLICY_DIR}/setup_eval_env_client.sh" "${run_args[@]}" "${env_gpu}" "${eval_env}" "${additional_info}" "${port}" "${host}"
    echo "[MAIN] eval finished"
}

mevoy_server() {
    local expected_bench=$1
    shift
    if [[ $# -ne 9 && $# -ne 10 ]]; then
        echo "Usage: $0 BENCH TASK CHECKPOINT EMBODIMENT ACTION SEED POLICY_GPU POLICY_ENV PORT [HOST]" >&2
        return 2
    fi
    local bench=$1 task=$2 ckpt=$3 robot=$4 action=$5 seed=$6 gpu=$7 policy_env=$8 port=$9
    local host=${10:-localhost} python_bin=python

    mevoy_check_args "${expected_bench}" "${bench}" "${robot}" "${action}"
    if [[ -x "${policy_env}/bin/python" ]]; then
        python_bin="${policy_env}/bin/python"
    else
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate "${policy_env}"
    fi

    exec env PYTHONPATH="${BENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" CUDA_VISIBLE_DEVICES="${gpu}" \
        "${python_bin}" "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${POLICY_DIR}/deploy.yml" --overrides \
        port="${port}" host="${host}" bench_name="${bench}" task_name="${task}" \
        ckpt_name="${ckpt}" env_cfg_type="${robot}" seed="${seed}" action_type="${action}"
}

mevoy_client() {
    local expected_bench=$1
    shift
    if [[ $# -ne 10 && $# -ne 11 ]]; then
        echo "Usage: $0 BENCH TASK CHECKPOINT EMBODIMENT ACTION SEED ENV_GPU EVAL_ENV ADDITIONAL_INFO PORT [HOST]" >&2
        return 2
    fi
    local bench=$1 task=$2 robot=$4 action=$5 seed=$6 gpu=$7 eval_env=$8
    local additional_info=$9 port=${10} host=${11:-localhost}

    mevoy_check_args "${expected_bench}" "${bench}" "${robot}" "${action}"
    mevoy_check_client_mode "${bench}"
    exec env PYTHONPATH="${BENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" CUDA_VISIBLE_DEVICES="${gpu}" \
        bash "${UTILS_DIR}/setup_env_client.sh" \
        "${UTILS_DIR}" "${POLICY_DIR}/deploy.yml" "${eval_env}" "${port}" "${bench}" "${task}" \
        "${robot}" "${POLICY_NAME}" "${additional_info}" "${BENCH_ROOT}" "${seed}" "${gpu}" "${host}"
}
