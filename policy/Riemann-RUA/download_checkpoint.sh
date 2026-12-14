#!/bin/bash
set -euo pipefail

# Download the frozen Riemann-RUA-27B (BF16, ~51 GB) checkpoint
# from Hugging Face Hub for RoboDojo evaluation.
#
# Usage:
#   bash policy/Riemann-RUA/download_checkpoint.sh [dest_dir] [hf_repo_id] [revision]
#
# Environment variables:
#   HF_REPO_ID   Hugging Face repository ID (default: bolwang/Riemann-RUA-27B)
#   HF_REVISION  Optional git revision / commit SHA (default: main)
#   HF_TOKEN     Optional Hugging Face read token (not required for public repo)

DEST_DIR="${1:-./checkpoints/Riemann-RUA-27B}"
REPO_ID="${2:-${HF_REPO_ID:-bolwang/Riemann-RUA-27B}}"
REVISION="${3:-${HF_REVISION:-main}}"

if [[ -z "${REPO_ID}" || "${REPO_ID}" == "<FILL_"* ]]; then
    echo "[Riemann-RUA] ERROR: Set HF_REPO_ID or pass the Hugging Face repository ID as arg 2." >&2
    echo "[Riemann-RUA] Example: bash policy/Riemann-RUA/download_checkpoint.sh ./checkpoints/Riemann-RUA-27B bolwang/Riemann-RUA-27B" >&2
    exit 2
fi

mkdir -p "${DEST_DIR}"
echo "[Riemann-RUA] Downloading ${REPO_ID} (rev=${REVISION}) -> ${DEST_DIR}"

if command -v hf >/dev/null 2>&1; then
    hf download "${REPO_ID}" --revision "${REVISION}" --local-dir "${DEST_DIR}"
elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "${REPO_ID}" --revision "${REVISION}" --local-dir "${DEST_DIR}"
else
    python - "${REPO_ID}" "${REVISION}" "${DEST_DIR}" <<'PY'
import os, sys
from huggingface_hub import snapshot_download

repo_id, revision, dest_dir = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(
    repo_id=repo_id,
    revision=revision,
    local_dir=dest_dir,
    token=os.environ.get("HF_TOKEN") or None,
)
PY
fi

if [[ ! -f "${DEST_DIR}/config.json" ]]; then
    echo "[Riemann-RUA] ERROR: Downloaded directory ${DEST_DIR} is missing config.json." >&2
    exit 1
fi

echo "[Riemann-RUA] Checkpoint ready at ${DEST_DIR}"
