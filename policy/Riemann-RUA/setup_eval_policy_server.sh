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
RUNTIME_ROOT="${SCRIPT_DIR}/runtime"
RUNTIME_SRC="${RUNTIME_ROOT}/src"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[SERVER] policy=${policy_name}, task=${task_name}, ckpt=${ckpt_name}, gpu=${policy_gpu_id}, policy_server_port=${policy_server_port}"

if [[ -f "${policy_conda_env}/bin/activate" ]]; then
    # Support passing a virtualenv / uv venv directory path as arg 9.
    # shellcheck disable=SC1091
    source "${policy_conda_env}/bin/activate"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${policy_conda_env}"
fi

# Read api_base and served model name from deploy.yml unless overridden by environment variables.
yaml_api_base="$(python -c '
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {}
print(str(cfg.get("api_base") or "").strip())
' "${yaml_file}")"
yaml_model="$(python -c '
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {}
print(str(cfg.get("model") or "Riemann-RUA-27B").strip())
' "${yaml_file}")"

external_api_base="${RIEMANN_RUA_API_BASE:-${yaml_api_base}}"
served_model_name="${RIEMANN_RUA_MODEL:-${VLLM_SERVED_MODEL_NAME:-${yaml_model}}}"
eval_env_type="$(printf '%s' "${EVAL_ENV_TYPE:-sim}" | tr '[:upper:]' '[:lower:]')"

# Auto-launch local vLLM in non-debug mode when no external api_base is configured (unless RIEMANN_RUA_START_VLLM=0).
start_vllm="${RIEMANN_RUA_START_VLLM:-}"
if [[ -z "${start_vllm}" ]]; then
    if [[ "${eval_env_type}" == "debug" || -n "${external_api_base}" ]]; then
        start_vllm="0"
    else
        start_vllm="1"
    fi
fi

VLLM_PID=""
POLICY_PID=""
cleanup() {
    if [[ -n "${POLICY_PID}" ]] && kill -0 "${POLICY_PID}" 2>/dev/null; then
        kill -TERM "${POLICY_PID}" 2>/dev/null || true
        wait "${POLICY_PID}" 2>/dev/null || true
    fi
    if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
        echo "[SERVER] Stopping local vLLM server (pid=${VLLM_PID})"
        kill -TERM "${VLLM_PID}" 2>/dev/null || true
        wait "${VLLM_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

effective_api_base="${external_api_base}"

if [[ "${start_vllm}" == "1" ]]; then
    model_path="${RIEMANN_RUA_MODEL_DIR:-${ckpt_name}}"
    if [[ -z "${model_path}" || "${model_path}" == "eval" || "${model_path}" == "<FILL_"* ]]; then
        echo "[SERVER] ERROR: Local vLLM mode requires a valid Riemann-RUA-27B checkpoint path, HuggingFace repo ID, or XPolicyLab checkpoint label in ckpt_name (or RIEMANN_RUA_MODEL_DIR), or set RIEMANN_RUA_API_BASE / api_base for an external endpoint." >&2
        exit 2
    fi

    # Resolve bare checkpoint labels via XPolicyLab's official checkpoint_resolver when available.
    # Explicit filesystem paths (starting with /, ./, ../) remain exclusive and never silently fall back.
    if [[ -n "${RIEMANN_RUA_MODEL_DIR:-}" ]]; then
        if [[ ! -d "${model_path}" ]]; then
            echo "[SERVER] ERROR: RIEMANN_RUA_MODEL_DIR does not exist: ${model_path}" >&2
            exit 2
        fi
    elif [[ "${model_path}" == /* || "${model_path}" == ./* || "${model_path}" == ../* ]]; then
        if [[ ! -d "${model_path}" ]]; then
            echo "[SERVER] ERROR: Explicit checkpoint path does not exist: ${model_path}" >&2
            exit 2
        fi
    elif [[ ! -d "${model_path}" && "${model_path}" != */* ]]; then
        resolved_ckpt="$(PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" python - "${SCRIPT_DIR}" "${XPL_ROOT}" "${bench_name}" "${model_path}" "${env_cfg_type}" "${action_type}" "${seed}" <<'PY' || true
import sys
from pathlib import Path

script_dir, xpl_root, bench, ckpt, env_cfg, action, seed = sys.argv[1:8]
model_cfg = {
    "bench_name": bench,
    "ckpt_name": ckpt,
    "env_cfg_type": env_cfg,
    "action_type": action,
    "seed": seed,
}
try:
    from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
    for ckpt_root in (Path(script_dir) / "checkpoints", Path(xpl_root) / "checkpoints"):
        try:
            path = resolve_checkpoint_root(
                model_cfg,
                ckpt_root,
                policy_dir=Path(script_dir),
                must_exist=True,
            )
            if path and Path(path).is_dir():
                print(str(path))
                break
        except FileNotFoundError:
            continue
except Exception:
    pass
PY
)"
        if [[ -n "${resolved_ckpt}" && -d "${resolved_ckpt}" ]]; then
            model_path="${resolved_ckpt}"
        elif [[ -d "${SCRIPT_DIR}/checkpoints/${model_path}" ]]; then
            model_path="${SCRIPT_DIR}/checkpoints/${model_path}"
        elif [[ -d "${XPL_ROOT}/checkpoints/${model_path}" ]]; then
            model_path="${XPL_ROOT}/checkpoints/${model_path}"
        else
            echo "[SERVER] ERROR: Could not resolve local checkpoint label '${model_path}'. Pass a local checkpoint directory, HuggingFace repo ID (org/repo), or download via policy/Riemann-RUA/download_checkpoint.sh." >&2
            exit 2
        fi
    fi

    if [[ -f "${XPL_ROOT}/utils/get_free_port.sh" ]]; then
        vllm_port="$(bash "${XPL_ROOT}/utils/get_free_port.sh")"
    else
        vllm_port="$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
    fi

    vllm_python="${VLLM_PYTHON:-$(command -v python)}"
    if [[ -z "${VLLM_TP_SIZE:-}" ]]; then
        IFS=',' read -r -a _gpu_arr <<< "${policy_gpu_id}"
        vllm_tp_size="${#_gpu_arr[@]}"
        if (( vllm_tp_size < 1 )); then
            vllm_tp_size=1
        fi
    else
        vllm_tp_size="${VLLM_TP_SIZE}"
    fi
    vllm_max_model_len="${VLLM_MAX_MODEL_LEN:-65536}"
    vllm_max_num_seqs="${VLLM_MAX_NUM_SEQS:-8}"
    vllm_gpu_mem_util="${VLLM_GPU_MEM_UTIL:-0.88}"
    vllm_max_images="${VLLM_MAX_CONTEXT_IMAGES:-16}"
    # Native 640x480 zero-downscaling requirement for RoboDojo (30x40 patch grid).
    vllm_min_pixels="${VLLM_MIN_PIXELS:-65536}"
    vllm_max_pixels="${VLLM_MAX_PIXELS:-327680}"
    vllm_enable_thinking="${VLLM_ENABLE_THINKING:-true}"
    vllm_reasoning_parser="${VLLM_REASONING_PARSER:-qwen3}"
    vllm_tool_call_parser="${VLLM_TOOL_CALL_PARSER:-qwen3_coder}"
    vllm_startup_timeout_s="${VLLM_STARTUP_TIMEOUT_S:-900}"

    vllm_args=(
        -u -m vllm.entrypoints.cli.main serve "${model_path}"
        --host 127.0.0.1
        --port "${vllm_port}"
        --served-model-name "${served_model_name}"
        --tensor-parallel-size "${vllm_tp_size}"
        --dtype bfloat16
        --kv-cache-dtype auto
        --max-model-len "${vllm_max_model_len}"
        --max-num-seqs "${vllm_max_num_seqs}"
        --gpu-memory-utilization "${vllm_gpu_mem_util}"
        --seed "${seed:-0}"
        --limit-mm-per-prompt "{\"image\":${vllm_max_images},\"video\":0}"
        --mm-processor-kwargs "{\"min_pixels\":${vllm_min_pixels},\"max_pixels\":${vllm_max_pixels}}"
        --chat-template-content-format openai
        --no-enable-prefix-caching
        --reasoning-parser "${vllm_reasoning_parser}"
        --enable-auto-tool-choice
        --tool-call-parser "${vllm_tool_call_parser}"
        --default-chat-template-kwargs "{\"enable_thinking\":${vllm_enable_thinking}}"
    )

    if "${vllm_python}" -m vllm.entrypoints.cli.main serve --help 2>&1 | grep -q -- "--mamba-cache-mode"; then
        vllm_args+=(--mamba-cache-mode align)
    fi

    if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
        read -r -a _vllm_extra_arr <<< "${VLLM_EXTRA_ARGS}"
        vllm_args+=("${_vllm_extra_arr[@]}")
    fi

    echo "[SERVER] Starting local Riemann-RUA-27B vLLM on 127.0.0.1:${vllm_port} (gpu=${policy_gpu_id}, tp=${vllm_tp_size}, max_pixels=${vllm_max_pixels}, model=${model_path}, served=${served_model_name})"
    env \
        CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
        TOKENIZERS_PARALLELISM=false \
        VLLM_NO_USAGE_STATS=1 \
        DO_NOT_TRACK=1 \
        VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}" \
        "${vllm_python}" "${vllm_args[@]}" &
    VLLM_PID=$!

    vllm_health_url="http://127.0.0.1:${vllm_port}/health"
    echo "[SERVER] Waiting for vLLM health at ${vllm_health_url} (timeout=${vllm_startup_timeout_s}s)..."
    waited=0
    while true; do
        if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
            echo "[SERVER] ERROR: Local vLLM process exited unexpectedly during startup." >&2
            wait "${VLLM_PID}" || true
            exit 1
        fi
        if NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost" python -c '
import sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=3) as resp:
        sys.exit(0 if resp.status == 200 else 1)
except Exception:
    sys.exit(1)
' "${vllm_health_url}"; then
            echo "[SERVER] Local vLLM server ready on http://127.0.0.1:${vllm_port}/v1"
            break
        fi
        if (( waited >= vllm_startup_timeout_s )); then
            echo "[SERVER] ERROR: Timed out waiting for local vLLM server after ${vllm_startup_timeout_s}s." >&2
            exit 124
        fi
        sleep 2
        waited=$((waited + 2))
    done

    effective_api_base="http://127.0.0.1:${vllm_port}/v1"
fi

overrides=(
    port="${policy_server_port}"
    host="${policy_server_host}"
    bench_name="${bench_name}"
    task_name="${task_name}"
    ckpt_name="${ckpt_name}"
    env_cfg_type="${env_cfg_type}"
    seed="${seed}"
    policy_name="${policy_name}"
    action_type="${action_type}"
    model="${served_model_name}"
)
if [[ -n "${effective_api_base}" ]]; then
    overrides+=(api_base="${effective_api_base}")
fi

env \
    PYTHONPATH="${RUNTIME_SRC}:${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    RIEMANN_RUA_RESOURCE_ROOT="${RIEMANN_RUA_RESOURCE_ROOT:-${RUNTIME_ROOT}}" \
    PYTHONWARNINGS=ignore::UserWarning \
    NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost" \
    no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost" \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    python "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${yaml_file}" \
        --overrides "${overrides[@]}" &
POLICY_PID=$!
wait "${POLICY_PID}"
