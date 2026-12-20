#!/usr/bin/env bash
# Single policy-env installer for FlashRUA, aligned with all merged XPolicyLab adapters
# (Mibot_RUA, PhysicalRSI, Era0, Meituan_Robotics_0, Spark_0).
#
#   - policy_env (arg 9, default policy/FlashRUA/.venv, Python 3.11):
#       Hosts XPolicyLab WebSocket server + SAM3 + Depth-Anything-V2 + FoundationStereo
#       in ONE single conflict-free environment (`pip check` clean).
#   - eval_env (arg 10, optional, RoboDojo's existing Isaac Sim Python):
#       Checks lightweight pure-Python client deps (`requirements-client.txt`, matching
#       Mibot_RUA bounds + httpx) and installs ONLY missing ones; never modifies PyTorch or Isaac Sim.
#
# Usage:
#   bash install.sh [--policy-python /path/to/flashrua_policy/bin/python] \
#                   [--eval-python /path/to/RoboDojo/bin/python] [--skip-torch]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="${XPL_ROOT}"
if [[ ! -f "${REPO_ROOT}/pyproject.toml" && -n "${FLASHRUA_REPO_ROOT:-}" ]]; then
    REPO_ROOT="${FLASHRUA_REPO_ROOT}"
fi

SAM3_REV="8a0d491a3db545df8ef4a72893a01dbb5de8a33d"
TORCH_INDEX_URL="${FLASHRUA_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
TORCH_SPEC="${FLASHRUA_TORCH_SPEC:-torch==2.9.1}"
TORCHVISION_SPEC="${FLASHRUA_TORCHVISION_SPEC:-torchvision==0.24.1}"

policy_python=""
eval_python=""
skip_torch=0

usage() {
    cat >&2 <<EOF
Usage: bash install.sh [options]
  --policy-python PATH   Dedicated policy/perception Python 3.11 binary (default: ${SCRIPT_DIR}/.venv)
  --eval-python PATH     RoboDojo evaluation-client Python (checks/installs only missing lightweight client deps)
  --skip-torch           Keep pre-installed PyTorch/Torchvision in --policy-python
  -h, --help             Show this message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --policy-python) policy_python="${2:?--policy-python requires a path}"; shift 2 ;;
        --eval-python) eval_python="${2:?--eval-python requires a path}"; shift 2 ;;
        --skip-torch) skip_torch=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *)
            if [[ -z "${eval_python}" ]]; then
                eval_python="$1"; shift
            else
                echo "[INSTALL][ERROR] Unexpected argument: $1" >&2; usage; exit 1
            fi
            ;;
    esac
done

_pip_install() {
    local py="$1"; shift
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "${py}" "$@"
    else
        "${py}" -m pip install "$@"
    fi
}

# --- 1. Evaluation-client Python (RoboDojo Isaac Sim env): lightweight check ONLY ---
if [[ -n "${eval_python}" ]]; then
    if [[ ! -x "${eval_python}" ]]; then
        echo "[INSTALL][ERROR] --eval-python not executable: ${eval_python}" >&2
        exit 1
    fi
    echo "[FlashRUA] Checking lightweight client deps in eval env: ${eval_python}"
    missing="$("${eval_python}" - <<'PY'
import importlib
specs = [
    ("numpy", "numpy>=1.24,<3"),
    ("scipy", "scipy>=1.10,<2"),
    ("PIL", "Pillow>=10,<13"),
    ("cv2", "opencv-python-headless>=4.8,<5"),
    ("yaml", "pyyaml>=5,<7"),
    ("httpx", "httpx>=0.27,<1"),
]
miss = []
for mod, pkg in specs:
    try:
        importlib.import_module(mod)
    except Exception:
        miss.append(pkg)
print(" ".join(miss))
PY
)"
    if [[ -n "${missing}" ]]; then
        echo "[FlashRUA] Installing missing client packages into eval env: ${missing}"
        # shellcheck disable=SC2086
        _pip_install "${eval_python}" ${missing}
    else
        echo "[FlashRUA] All client packages already present in eval env (Isaac Sim untouched)."
    fi
    if [[ -f "${REPO_ROOT}/pyproject.toml" && ! -d "${SCRIPT_DIR}/runtime/flashrua" ]]; then
        _pip_install "${eval_python}" --no-build-isolation --no-deps -e "${REPO_ROOT}"
    fi
fi

# --- 2. Single Policy + Perception Python (SAM3 + Depth-Anything-V2 + FoundationStereo + XPolicyLab) ---
if [[ -z "${policy_python}" ]]; then
    venv_dir="${POLICY_VENV:-${SCRIPT_DIR}/.venv}"
    if [[ ! -x "${venv_dir}/bin/python" ]]; then
        base_py="$(command -v python3.11 || command -v python3.10 || command -v python3)"
        echo "[FlashRUA] Creating dedicated policy venv at ${venv_dir} using ${base_py}"
        if command -v uv >/dev/null 2>&1; then
            uv venv "${venv_dir}" --python "${base_py}"
        else
            "${base_py}" -m venv "${venv_dir}"
        fi
    fi
    policy_python="${venv_dir}/bin/python"
fi

if [[ ! -x "${policy_python}" ]]; then
    echo "[INSTALL][ERROR] --policy-python not executable: ${policy_python}" >&2
    exit 1
fi
"${policy_python}" -c 'import sys; assert sys.version_info >= (3, 10), f"Python >=3.10 required, got {sys.version}"'

echo "[FlashRUA] Installing single policy/perception environment into: ${policy_python}"
if [[ "${skip_torch}" -eq 0 ]]; then
    _pip_install "${policy_python}" "${TORCH_SPEC}" "${TORCHVISION_SPEC}" --index-url "${TORCH_INDEX_URL}"
fi
if [[ -f "${XPL_ROOT}/pyproject.toml" ]] && grep -q 'name = "xpolicylab"' "${XPL_ROOT}/pyproject.toml" 2>/dev/null; then
    _pip_install "${policy_python}" -e "${XPL_ROOT}"
elif [[ -f "${REPO_ROOT}/pyproject.toml" && ! -d "${SCRIPT_DIR}/runtime/flashrua" ]]; then
    _pip_install "${policy_python}" --no-build-isolation --no-deps -e "${REPO_ROOT}"
fi
_pip_install "${policy_python}" \
    -r "${SCRIPT_DIR}/requirements-policy.txt" \
    "git+https://github.com/facebookresearch/sam3.git@${SAM3_REV}"

if command -v uv >/dev/null 2>&1; then
    uv pip check --python "${policy_python}"
elif "${policy_python}" -m pip --version >/dev/null 2>&1; then
    "${policy_python}" -m pip check
fi

"${policy_python}" -c '
import torch, torchvision, timm, omegaconf, einops, ftfy, iopath, transformers, fastapi, uvicorn, websockets, httpx, huggingface_hub, sam3
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
print(f"[FlashRUA] Policy env ready: torch={torch.__version__}, timm={timm.__version__}, transformers={transformers.__version__}, httpx={httpx.__version__}, websockets={websockets.__version__}")
'
echo "[FlashRUA] Next: HF_TOKEN=<your_hf_token> bash policy/FlashRUA/download_checkpoints.sh \"${policy_python}\""
