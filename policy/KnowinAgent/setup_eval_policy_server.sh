#!/usr/bin/env bash
# Start verified local perception services (MoGe-3, SAM3) and the XPolicyLab KnowinAgent policy server.
set -euo pipefail

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
policy_env=$8
policy_server_port=$9
policy_server_host=${10:-localhost}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${XPOLICYLAB_ROOT:-${SCRIPT_DIR}/../..}" && pwd)"
if [[ ! -f "${XPL_ROOT}/setup_policy_server.py" || ! -d "${XPL_ROOT}/utils" ]]; then
    echo "[KnowinAgent][ERROR] set XPOLICYLAB_ROOT to the XPolicyLab checkout" >&2
    exit 2
fi
case "${EVAL_ENV_TYPE:-sim}" in
    sim|"")
        if [[ "${KNOWIN_AGENT_DRY_RUN:-0}" == "1" ]]; then
            echo "[KnowinAgent][ERROR] KNOWIN_AGENT_DRY_RUN=1 requires EVAL_ENV_TYPE=debug" >&2
            exit 2
        fi
        ;;
    debug) export KNOWIN_AGENT_DRY_RUN=1 ;;
    *) echo "[KnowinAgent][ERROR] supported EVAL_ENV_TYPE values: sim, debug" >&2; exit 2 ;;
esac

BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
ROBODOJO_EVAL_ROOT="${ROBODOJO_ROOT:-${BENCH_ROOT}}"
policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${SCRIPT_DIR}/deploy.yml"

policy_env_path="${policy_env}"
if [[ "${policy_env_path}" == "uv" ]]; then
    policy_env_path="${ROBODOJO_EVAL_ROOT}/.venv"
fi

if [[ -x "${policy_env_path}" && ! -d "${policy_env_path}" ]]; then
    python_bin="${policy_env_path}"
elif [[ -x "${policy_env_path}/bin/python" ]]; then
    python_bin="${policy_env_path}/bin/python"
elif [[ -x "${policy_env_path}/bin/python3" ]]; then
    python_bin="${policy_env_path}/bin/python3"
elif [[ "${policy_env_path}" == /* || "${policy_env_path}" == ./* || "${policy_env_path}" == ../* ]]; then
    echo "[KnowinAgent][ERROR] policy server Python/environment path not found: ${policy_env_path}" >&2
    exit 2
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${policy_env}"
    python_bin="$(command -v python)"
fi

if [[ "${EVAL_ENV_TYPE:-sim}" != "debug" && "${KNOWIN_AGENT_START_SERVICES:-1}" != "0" ]]; then
    bash "${SCRIPT_DIR}/services/start_services.sh" "${policy_gpu_id}"
fi

echo "[KnowinAgent][SERVER] policy=${policy_name}, task=${task_name}, port=${policy_server_port}"
cd "${XPL_ROOT}"
exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS=ignore::UserWarning \
    KNOWIN_AGENT_PYTHON="${KNOWIN_AGENT_PYTHON:-${python_bin}}" \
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
