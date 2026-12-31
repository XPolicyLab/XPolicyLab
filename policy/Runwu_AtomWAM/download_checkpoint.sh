#!/usr/bin/env bash
set -euo pipefail

# Download Runwu-AtomWAM checkpoint and required public base models into policy/Runwu_AtomWAM/weights.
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

mkdir -p "${WEIGHTS_DIR}"

python3 - "${WEIGHTS_DIR}" "${DOWNLOAD_SOURCE}" "${HF_REPO}" "${HF_REVISION}" "${MS_REPO}" \
          "${QWEN_VL_REPO}" "${FLUX2_REPO}" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import re
import sys

weights_dir = Path(sys.argv[1]).resolve()
source = sys.argv[2]
hf_repo, hf_rev, ms_repo = sys.argv[3], sys.argv[4], sys.argv[5]
qwen_repo, flux2_repo = sys.argv[6], sys.argv[7]

wam_dir = weights_dir / "wam"
qwen_dir = weights_dir / "Qwen3-VL-4B-Instruct"
flux_dir = weights_dir / "FLUX.2-klein-base-4B"

need_wam = not all((wam_dir / f).is_file() for f in ("model.pt", "awomo_config.json", "dataset_stats.json", "SHA256SUMS"))
need_qwen = not (qwen_dir / "config.json").is_file()
need_vae = not (flux_dir / "vae" / "config.json").is_file()

downloaded_wam = False
if need_wam or need_qwen or need_vae:
    if source == "huggingface":
        from huggingface_hub import snapshot_download

        if need_wam:
            snapshot_download(hf_repo, revision=hf_rev, allow_patterns=["wam/*"], local_dir=weights_dir)
            downloaded_wam = True
        if need_qwen:
            snapshot_download(qwen_repo, local_dir=qwen_dir)
        if need_vae:
            snapshot_download(flux2_repo, allow_patterns=["vae/*"], local_dir=flux_dir)
    elif source == "modelscope":
        from modelscope.hub.snapshot_download import snapshot_download as ms_download

        if need_wam:
            ms_download(ms_repo, allow_patterns=["wam/*"], local_dir=str(weights_dir))
            downloaded_wam = True
        if need_qwen:
            ms_download(qwen_repo, local_dir=str(qwen_dir))
        if need_vae:
            ms_download(flux2_repo, allow_patterns=["vae/*"], local_dir=str(flux_dir))
    else:
        raise SystemExit(f"Unsupported DOWNLOAD_SOURCE={source!r}")
else:
    print(f"[download] All Runwu-AtomWAM checkpoints and base models already exist under: {weights_dir}")

sums_file = wam_dir / "SHA256SUMS"
if not sums_file.is_file():
    raise FileNotFoundError(f"Missing required checksum manifest: {sums_file}")

verify_existing = os.environ.get("VERIFY_EXISTING_SHA256", "0").strip().lower() in ("1", "true", "yes")
required = {"awomo_config.json", "dataset_stats.json", "model.pt"}
seen: set[str] = set()
for line in sums_file.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    expected, name = line.split(maxsplit=1)
    name = name.strip()
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or name != Path(name).name:
        raise ValueError(f"Invalid SHA256SUMS entry for {name!r}")
    target = wam_dir / name
    if not target.is_file():
        raise FileNotFoundError(f"Missing checkpoint file listed in SHA256SUMS: {target}")
    seen.add(name)
    if downloaded_wam or verify_existing:
        h = hashlib.sha256()
        with target.open("rb") as fp:
            for chunk in iter(lambda: fp.read(8 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch for {target}: got {h.hexdigest()}, expected {expected}")

if not required.issubset(seen):
    raise ValueError(f"SHA256SUMS missing required entries: {sorted(required - seen)}")

cfg = json.loads((wam_dir / "awomo_config.json").read_text(encoding="utf-8"))
if cfg.get("history_schedule") != "ms20_52s_t0_fullres":
    raise ValueError(
        f"Expected history_schedule='ms20_52s_t0_fullres' in {wam_dir / 'awomo_config.json'}, "
        f"got {cfg.get('history_schedule')!r}"
    )

print(f"[download] Verified Runwu-AtomWAM weights in {weights_dir}")
PY
