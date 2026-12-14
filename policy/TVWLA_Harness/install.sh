#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_OUTER="$(cd "${SCRIPT_DIR}/../../../.." 2>/dev/null && pwd || true)"
if [[ -z "${TVWLA_ROOT:-}" ]]; then
    if [[ -n "${DEFAULT_OUTER}" && -f "${DEFAULT_OUTER}/pyproject.toml" && -d "${DEFAULT_OUTER}/src/tvwla" ]]; then
        TVWLA_ROOT="${DEFAULT_OUTER}"
    else
        TVWLA_ROOT="${SCRIPT_DIR}/vendor"
    fi
fi

echo "[TVWLA_Harness v9.0] Installing dependencies (TVWLA_ROOT=${TVWLA_ROOT})"
python -m pip install --upgrade pip
python -m pip install websockets msgpack msgpack-numpy pyyaml pillow numpy scipy torch torchvision dashscope pydantic python-dotenv h5py opencv-python-headless pyzmq matplotlib osqp av pyarrow timm transformers einops safetensors huggingface_hub ftfy sentencepiece protobuf regex tqdm accelerate psutil
python -m pip install --no-deps diffusers==0.36.0
if [[ -f "${TVWLA_ROOT}/pyproject.toml" ]]; then
    python -m pip install -e "${TVWLA_ROOT}" --no-deps
fi
python -m pip check || true
echo "[TVWLA_Harness v9.0] Installation complete."
