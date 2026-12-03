#!/bin/bash
# Download everything RoboActualizer needs for RoboTwin 2.0 evaluation, into policy/RoboActualizer/:
#   checkpoints/<CKPT_NAME>/{step_262935.pt, dataset_stats.json, config.yaml}   policy weights (Hugging Face)
#   RoboActualizer/checkpoints/vjepa2/vjepa2_1_vit_large_384.pt              frozen V-JEPA 2.1 ViT-L encoder (Meta)
#   RoboActualizer/checkpoints/{DiffSynth-Studio,Wan-AI}/...                   umT5-XXL text encoder + tokenizer (ModelScope)
# plus the V-JEPA 2 model code in the torch hub cache.
#
# Usage (inside the policy environment):  bash download_checkpoints.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RA_ROOT="${SCRIPT_DIR}/RoboActualizer"
PY="${PYTHON:-python}"
HF_REPO="${ROBOACTUALIZER_HF_REPO:-Roboactualizer/RoboActualizer}"   # https://huggingface.co/Roboactualizer/RoboActualizer
CKPT_NAME="${ROBOACTUALIZER_CKPT_NAME:-robotwin_clean50_ep15_ashift1}"
CKPT_DIR="${SCRIPT_DIR}/checkpoints/${CKPT_NAME}"

echo "[1/4] policy checkpoint ${HF_REPO}/${CKPT_NAME} -> ${CKPT_DIR}"
mkdir -p "${CKPT_DIR}"
"${PY}" - "${HF_REPO}" "${CKPT_NAME}" "${SCRIPT_DIR}/checkpoints" <<'PY'
import sys
from huggingface_hub import hf_hub_download
repo, name, out = sys.argv[1:4]
for f in ("step_262935.pt", "dataset_stats.json", "config.yaml"):
    print(hf_hub_download(repo, f"{name}/{f}", local_dir=out))
PY
(cd "${CKPT_DIR}" && sha256sum -c "${SCRIPT_DIR}/${CKPT_NAME}.SHA256SUMS")

echo "[2/4] V-JEPA 2.1 ViT-L/16 (384) encoder"
mkdir -p "${RA_ROOT}/checkpoints/vjepa2"
VJEPA="${RA_ROOT}/checkpoints/vjepa2/vjepa2_1_vit_large_384.pt"
[ -s "${VJEPA}" ] || wget -q -O "${VJEPA}" https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt
ls -la "${VJEPA}"

echo "[3/4] V-JEPA 2 model code (torch hub cache)"
"${PY}" -c "import torch; torch.hub.list('facebookresearch/vjepa2', trust_repo=True)" > /dev/null

echo "[4/4] umT5-XXL text encoder + tokenizer (Wan; ModelScope)"
(cd "${RA_ROOT}" && PYTHONPATH="${RA_ROOT}/src" "${PY}" - <<'PY'
from Roboactualizer.models.wan22.helpers.loader import _resolve_configs
text_cfg, tok_cfg = _resolve_configs(model_id="Wan-AI/Wan2.2-TI2V-5B", tokenizer_model_id="Wan-AI/Wan2.1-T2V-1.3B")
for c in (text_cfg, tok_cfg):
    c.download_if_necessary()
    print(c.path)
PY
)
echo "done"
