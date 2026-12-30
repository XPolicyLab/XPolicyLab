#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${GALBOT_ASSET_DIR:-${SCRIPT_DIR}/checkpoints}"
DEMO_TARGET="${GALBOT_OFFICIAL_DEMO_ROOT:-${SCRIPT_DIR}/official_demos}"
SOURCE="huggingface"
WITH_DEMOS="${DOWNLOAD_OFFICIAL_DEMOS:-0}"

for arg in "$@"; do
    case "${arg}" in
        huggingface|modelscope) SOURCE="${arg}" ;;
        --with-demos) WITH_DEMOS=1 ;;
        *) echo "Usage: bash download_assets.sh [huggingface|modelscope] [--with-demos]" >&2; exit 2 ;;
    esac
done

CKPT_NAME="sam3.1_multiplex.pt"
EXPECTED_SAM_SHA256="0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"
mkdir -p "${TARGET}"

if [[ "${SOURCE}" == "modelscope" ]]; then
    python -m pip install -q modelscope
    modelscope download --model facebook/sam3.1 "${CKPT_NAME}" --local_dir "${TARGET}"
else
    python -m pip install -q "huggingface_hub>=0.24"
    python - "${TARGET}" "${CKPT_NAME}" <<'PY'
import sys
from huggingface_hub import hf_hub_download

path = hf_hub_download("facebook/sam3.1", sys.argv[2], local_dir=sys.argv[1])
print(f"[assets] downloaded {path}")
PY
fi

python - "${TARGET}/${CKPT_NAME}" "${EXPECTED_SAM_SHA256}" <<'PY'
import hashlib, sys
with open(sys.argv[1], "rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
if digest != sys.argv[2]:
    raise SystemExit(f"[assets] SHA-256 mismatch for {sys.argv[1]}: got {digest}, expected {sys.argv[2]}")
PY
echo "[assets] SAM 3.1 ready: ${TARGET}/${CKPT_NAME}"

if [[ "${WITH_DEMOS}" == "1" ]]; then
    mkdir -p "${DEMO_TARGET}"
    python -m pip install -q "huggingface_hub>=0.24"
    python - "${DEMO_TARGET}" <<'PY'
import sys
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="RoboDojo-Benchmark/RoboDojo",
    repo_type="dataset",
    revision="7289160159f9",
    allow_patterns=[
        "data/RoboDojo/*/arx_x5/preview_video/**",
        "data/RoboDojo/*/arx_x5/meta/tasks.parquet",
        "data/RoboDojo_ee_lerobot_v30_video/**",
    ],
    local_dir=sys.argv[1],
)
print(f"[assets] official RoboDojo demonstrations ready: {path}")
PY
fi
