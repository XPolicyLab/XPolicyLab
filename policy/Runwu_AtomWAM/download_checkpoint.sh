#!/usr/bin/env bash
set -euo pipefail

# Download Runwu-AtomWAM weights and required public base models into policy/Runwu_AtomWAM/weights.
# Usage:
#   bash download_checkpoint.sh [TARGET_WEIGHTS_DIR]
#   DOWNLOAD_SOURCE=huggingface bash download_checkpoint.sh [TARGET_WEIGHTS_DIR]
#
# Supports ModelScope (default: saltyfiiiish/Runwu-AtomWAM) and Hugging Face (DOWNLOAD_SOURCE=huggingface).

WEIGHTS_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/weights}"
DOWNLOAD_SOURCE="${DOWNLOAD_SOURCE:-modelscope}"
MS_REPO="${MS_REPO:-saltyfiiiish/Runwu-AtomWAM}"
HF_REPO="${HF_REPO:-asaltyfish/Runwu-AtomWAM}"
HF_REVISION="${HF_REVISION:-main}"

QWEN_VL_REPO="${QWEN_VL_REPO:-Qwen/Qwen3-VL-4B-Instruct}"
FLUX2_REPO="${FLUX2_REPO:-black-forest-labs/FLUX.2-klein-base-4B}"
if [[ -z "${RYNNBRAIN_REPO:-}" ]]; then
    if [[ "${DOWNLOAD_SOURCE}" == "modelscope" ]]; then
        RYNNBRAIN_REPO="DAMO_Academy/RynnBrain1.1-9B"
    else
        RYNNBRAIN_REPO="Alibaba-DAMO-Academy/RynnBrain1.1-9B"
    fi
fi

mkdir -p "${WEIGHTS_DIR}"

if [[ -f "${WEIGHTS_DIR}/wam/model.pt" && -f "${WEIGHTS_DIR}/planner_adapter/adapter_model.safetensors" \
      && -d "${WEIGHTS_DIR}/Qwen3-VL-4B-Instruct" && -d "${WEIGHTS_DIR}/FLUX.2-klein-base-4B/vae" \
      && -d "${WEIGHTS_DIR}/RynnBrain1.1-9B" ]]; then
    echo "[download] All Runwu-AtomWAM checkpoints and base models already exist under: ${WEIGHTS_DIR}"
    exit 0
fi

python3 - "${WEIGHTS_DIR}" "${DOWNLOAD_SOURCE}" "${HF_REPO}" "${HF_REVISION}" "${MS_REPO}" \
          "${QWEN_VL_REPO}" "${FLUX2_REPO}" "${RYNNBRAIN_REPO}" <<'PY'
import hashlib
from pathlib import Path
import re
import sys

weights_dir = Path(sys.argv[1]).resolve()
source = sys.argv[2]
hf_repo, hf_rev, ms_repo = sys.argv[3], sys.argv[4], sys.argv[5]
qwen_repo, flux2_repo, rynnbrain_repo = sys.argv[6], sys.argv[7], sys.argv[8]

if source == "huggingface":
    from huggingface_hub import snapshot_download

    snapshot_download(
        hf_repo,
        revision=hf_rev,
        allow_patterns=["wam/*", "planner_adapter/*"],
        local_dir=weights_dir,
    )
    snapshot_download(qwen_repo, local_dir=weights_dir / "Qwen3-VL-4B-Instruct")
    snapshot_download(flux2_repo, allow_patterns=["vae/*"], local_dir=weights_dir / "FLUX.2-klein-base-4B")
    snapshot_download(rynnbrain_repo, local_dir=weights_dir / "RynnBrain1.1-9B")
elif source == "modelscope":
    from modelscope.hub.snapshot_download import snapshot_download as ms_download

    ms_download(ms_repo, allow_patterns=["wam/*", "planner_adapter/*"], local_dir=str(weights_dir))
    ms_download(qwen_repo, local_dir=str(weights_dir / "Qwen3-VL-4B-Instruct"))
    ms_download(flux2_repo, allow_patterns=["vae/*"], local_dir=str(weights_dir / "FLUX.2-klein-base-4B"))
    ms_download(rynnbrain_repo, local_dir=str(weights_dir / "RynnBrain1.1-9B"))
else:
    raise SystemExit(f"Unsupported DOWNLOAD_SOURCE={source!r}")

wam_dir = weights_dir / "wam"
sums_file = wam_dir / "SHA256SUMS"
if sums_file.is_file():
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError(f"Invalid SHA256 entry for {name}")
        target = wam_dir / name.strip()
        h = hashlib.sha256()
        with target.open("rb") as fp:
            for chunk in iter(lambda: fp.read(8 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch for {target}: got {h.hexdigest()}, expected {expected}")

print(f"[download] Verified Runwu-AtomWAM weights in {weights_dir}")
PY
