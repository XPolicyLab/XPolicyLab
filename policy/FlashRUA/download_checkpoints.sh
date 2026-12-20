#!/usr/bin/env bash
# Download open-source perception repos & weights for FlashRUA into checkpoints/models (or $FLASHRUA_MODELS_DIR).
# - FoundationStereo (NVlabs/FoundationStereo 23-51-11), Depth-Anything-V2-Metric-Indoor-Base,
#   dinov2, and timm edgenext_small are public (no token required).
# - SAM3 (facebook/sam3) is a gated Meta HuggingFace repository; export HF_TOKEN after accepting
#   its license on HuggingFace, or place sam3.pt manually at $MODELS_DIR/sam3/sam3.pt.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${FLASHRUA_MODELS_DIR:-}" ]]; then
    MODELS_DIR="${FLASHRUA_MODELS_DIR}"
elif [[ -f "${SCRIPT_DIR}/../../pyproject.toml" ]] && ! grep -q 'name = "xpolicylab"' "${SCRIPT_DIR}/../../pyproject.toml" 2>/dev/null; then
    MODELS_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)/.models"
else
    MODELS_DIR="${SCRIPT_DIR}/checkpoints/models"
fi

FS_REV="6e88068"
DINOV2_REV="7764ea0"
PYTHON_BIN="${1:-python3}"

mkdir -p "${MODELS_DIR}/sam3" \
         "${MODELS_DIR}/foundation_stereo/pretrained_models/23-51-11" \
         "${MODELS_DIR}/depth-anything-v2-metric-indoor-base" \
         "${MODELS_DIR}/torch_home/hub" \
         "${MODELS_DIR}/hf_cache"

echo "[FlashRUA] Staging pinned open-source perception repos & weights into ${MODELS_DIR}..."

if [[ ! -d "${MODELS_DIR}/foundation_stereo/core" ]]; then
    git clone https://github.com/NVlabs/FoundationStereo.git "${MODELS_DIR}/foundation_stereo"
    git -C "${MODELS_DIR}/foundation_stereo" checkout "${FS_REV}"
fi
if [[ ! -d "${MODELS_DIR}/torch_home/hub/facebookresearch_dinov2_main" ]]; then
    git clone https://github.com/facebookresearch/dinov2.git "${MODELS_DIR}/torch_home/hub/facebookresearch_dinov2_main"
    git -C "${MODELS_DIR}/torch_home/hub/facebookresearch_dinov2_main" checkout "${DINOV2_REV}"
fi

HF_HOME="${MODELS_DIR}/hf_cache" TORCH_HOME="${MODELS_DIR}/torch_home" "${PYTHON_BIN}" - <<PY
import os
from huggingface_hub import hf_hub_download, snapshot_download

models_dir = "${MODELS_DIR}"
for fname in ("23-51-11/cfg.yaml", "23-51-11/model_best_bp2.pth"):
    hf_hub_download(
        repo_id="nvlabs/FoundationStereo",
        filename=fname,
        local_dir=os.path.join(models_dir, "foundation_stereo", "pretrained_models"),
    )
snapshot_download(
    repo_id="depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
    local_dir=os.path.join(models_dir, "depth-anything-v2-metric-indoor-base"),
)
try:
    import timm
    timm.create_model("edgenext_small", pretrained=True)
    print("[FlashRUA] Pre-cached timm edgenext_small weights for offline FoundationStereo.")
except Exception as exc:
    print(f"[WARN] Could not pre-cache timm edgenext_small ({exc}); pass policy Python to pre-cache offline.")
try:
    hf_hub_download(
        repo_id="facebook/sam3",
        filename="sam3.pt",
        local_dir=os.path.join(models_dir, "sam3"),
    )
except Exception as exc:
    print(f"[WARN] Could not download gated facebook/sam3 automatically ({exc}). "
          f"Export HF_TOKEN after accepting Meta SAM3 license on HuggingFace, or place sam3.pt at "
          f"{os.path.join(models_dir, 'sam3', 'sam3.pt')}.")
print("[FlashRUA] Open-source perception checkpoints staged successfully.")
PY
