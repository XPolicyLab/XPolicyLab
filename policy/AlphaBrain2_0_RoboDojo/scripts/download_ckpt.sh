#!/bin/bash
set -euo pipefail

CKPT_NAME=${1:-AlphaBrain2_0_RoboDojo}
DOWNLOAD_SOURCE=${DOWNLOAD_SOURCE:-hf}
HF_REPO_ID=${HF_REPO_ID:-AlphaBrain2/AlphaBrain2_0-RoboDojo-preview1215}
HF_REVISION=${HF_REVISION:-bff82ae4a64e487c24c5a98bd75b1a2918440d8b}
MODELSCOPE_REPO_ID=${MODELSCOPE_REPO_ID:-AlphaBrain2/AlphaBrain2_0-RoboDojo-preview1215}
MODELSCOPE_REVISION=${MODELSCOPE_REVISION:-master}
EXPECTED_MODEL_SHA256=${EXPECTED_MODEL_SHA256-c955fd00a42fe1ef1d18ab0c05ed2e02bd8cf4ab9cf4e627d4e6df6e6855febf}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POLICY_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_DIR="${POLICY_DIR}/checkpoints/${CKPT_NAME}"

mkdir -p "${TARGET_DIR}"

echo "[DOWNLOAD] source=${DOWNLOAD_SOURCE}, target=${TARGET_DIR}"

if [[ "${DOWNLOAD_SOURCE}" == "hf" ]]; then
    python - "${HF_REPO_ID}" "${HF_REVISION}" "${TARGET_DIR}" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, revision, local_dir = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(repo_id=repo_id, revision=revision, local_dir=local_dir)
PY
elif [[ "${DOWNLOAD_SOURCE}" == "modelscope" ]]; then
    if ! python -c "import modelscope" >/dev/null 2>&1; then
        echo "[DOWNLOAD] 'modelscope' package is not installed. Run: python -m pip install modelscope" >&2
        exit 1
    fi
    python - "${MODELSCOPE_REPO_ID}" "${MODELSCOPE_REVISION}" "${TARGET_DIR}" <<'PY'
import sys
from modelscope.hub.snapshot_download import snapshot_download

repo_id, revision, local_dir = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(model_id=repo_id, revision=revision, local_dir=local_dir)
PY
else
    echo "Unsupported DOWNLOAD_SOURCE=${DOWNLOAD_SOURCE} (expected 'hf' or 'modelscope')" >&2
    exit 1
fi

REQUIRED_ASSETS=(
    "model.safetensors"
    "model_config.json"
    "norm_stats.json"
    "vlm_config/chat_template.json"
    "vlm_config/config.json"
    "vlm_config/generation_config.json"
    "vlm_config/merges.txt"
    "vlm_config/preprocessor_config.json"
    "vlm_config/tokenizer.json"
    "vlm_config/tokenizer_config.json"
    "vlm_config/video_preprocessor_config.json"
    "vlm_config/vocab.json"
)
for req in "${REQUIRED_ASSETS[@]}"; do
    if [[ ! -s "${TARGET_DIR}/${req}" ]]; then
        echo "[DOWNLOAD] Missing or empty required checkpoint asset: ${TARGET_DIR}/${req}" >&2
        exit 1
    fi
done

if [[ -n "${EXPECTED_MODEL_SHA256:-}" ]]; then
    echo "${EXPECTED_MODEL_SHA256}  ${TARGET_DIR}/model.safetensors" | sha256sum -c -
fi

SHA_MANIFEST="${CKPT_SHA256_FILE:-${TARGET_DIR}/SHA256SUMS}"
if [[ -f "${SHA_MANIFEST}" ]]; then
    echo "[DOWNLOAD] Verifying SHA-256 manifest: ${SHA_MANIFEST}"
    (cd "${TARGET_DIR}" && sha256sum -c "${SHA_MANIFEST}")
fi

echo "[DOWNLOAD] Checkpoint verified (${#REQUIRED_ASSETS[@]} required files) at ${TARGET_DIR}"
