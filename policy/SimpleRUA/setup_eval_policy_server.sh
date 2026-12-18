#!/usr/bin/env bash
# Official XPolicyLab 10-argument policy server entrypoint for SimpleRUA.
set -euo pipefail

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
policy_uv_env=${8:-uv}
policy_server_port=$9
policy_server_host=${10:-localhost}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"
policy_name="${XPL_POLICY_NAME:-$(basename "${SCRIPT_DIR}")}"
yaml_file="${XPL_DEPLOY_YML:-${SCRIPT_DIR}/deploy.yml}"

# Merge both NO_PROXY and no_proxy, adding loopback and policy server host.
_merged_no_proxy="127.0.0.1,localhost,${policy_server_host}"
[[ -n "${NO_PROXY:-}" ]] && _merged_no_proxy="${_merged_no_proxy},${NO_PROXY}"
[[ -n "${no_proxy:-}" ]] && _merged_no_proxy="${_merged_no_proxy},${no_proxy}"
export NO_PROXY="${_merged_no_proxy}"
export no_proxy="${_merged_no_proxy}"

YAML_PYTHON="${PYTHON:-python3}"

_abs_no_deref() {
    local p=$1
    echo "$(cd "$(dirname "$p")" && pwd)/$(basename "$p")"
}

resolve_server_python() {
    local env_arg=$1
    if [[ "${env_arg}" == "uv" ]]; then
        local cfg_path
        cfg_path="$("${YAML_PYTHON}" - <<PY
import yaml
from pathlib import Path
script_dir = Path("${SCRIPT_DIR}")
cfg = yaml.safe_load(open("${yaml_file}", encoding="utf-8")) or {}
path = Path(cfg.get("policy_uv_env_path", ".")).expanduser()
print((script_dir / path).resolve() if not path.is_absolute() else path)
PY
)"
        if [[ -x "${cfg_path}/.venv/bin/python" ]]; then
            _abs_no_deref "${cfg_path}/.venv/bin/python"
            return 0
        fi
        if [[ -x "${cfg_path}/bin/python" ]]; then
            _abs_no_deref "${cfg_path}/bin/python"
            return 0
        fi
        echo "[SERVER][ERROR] uv policy environment not found under policy_uv_env_path=${cfg_path}" >&2
        return 1
    fi

    # Anchor any relative path unconditionally to SCRIPT_DIR (never caller CWD),
    # without dereferencing virtualenv python symlinks (preserves sys.prefix).
    local resolved="${env_arg}"
    if [[ "${resolved}" != /* ]]; then
        resolved="${SCRIPT_DIR}/${resolved}"
    fi

    if [[ -x "${resolved}" && ! -d "${resolved}" ]]; then
        _abs_no_deref "${resolved}"
        return 0
    fi
    if [[ -x "${resolved}/bin/python" ]]; then
        _abs_no_deref "${resolved}/bin/python"
        return 0
    fi
    if [[ -x "${resolved}/.venv/bin/python" ]]; then
        _abs_no_deref "${resolved}/.venv/bin/python"
        return 0
    fi

    if [[ "${env_arg}" != */* ]] && command -v conda >/dev/null 2>&1; then
        local conda_base
        conda_base="$(conda info --base 2>/dev/null || true)"
        if [[ -n "${conda_base}" && -x "${conda_base}/envs/${env_arg}/bin/python" ]]; then
            _abs_no_deref "${conda_base}/envs/${env_arg}/bin/python"
            return 0
        fi
    fi

    echo "[SERVER][ERROR] Requested policy environment not found: ${env_arg}" >&2
    return 1
}

PYTHON_EXEC="$(resolve_server_python "${policy_uv_env}")"

cd "${XPL_ROOT}"
action_dim=$(bash "${UTILS_DIR}/get_action_dim.sh" "${BENCH_ROOT}" "${env_cfg_type}")

echo "[SERVER] policy=${policy_name}, task=${task_name}, port=${policy_server_port}, python=${PYTHON_EXEC}"
exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS=ignore::UserWarning \
    PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}:${PYTHONPATH:-}" \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    "${PYTHON_EXEC}" "${XPL_ROOT}/setup_policy_server.py" \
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
            action_type="${action_type}" \
            action_dim="${action_dim}"
