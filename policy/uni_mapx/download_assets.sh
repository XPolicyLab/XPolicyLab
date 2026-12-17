#!/usr/bin/env bash
# Fetch the two external vision checkpoints only when missing.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${XINGHAN_WEIGHTS_ROOT:?Set XINGHAN_WEIGHTS_ROOT to the vision weights directory}"
stereo=FoundationStereo/pretrained_models/23-51-11
if [[ ! -d FoundationStereo/core ]]; then
    echo "Install the FoundationStereo source tree under $PWD/FoundationStereo first." >&2
    exit 1
fi
if [[ ! -s sam3/sam3.pt ]]; then
    hf download facebook/sam3 sam3.pt --local-dir sam3
fi
if [[ ! -s "$stereo/cfg.yaml" || ! -s "$stereo/model_best_bp2.pth" ]]; then
    mkdir -p "$stereo"
    gdown --folder 'https://drive.google.com/drive/folders/1BbhoPliFqPJlrtD65TgNX49sJYuYcwA-' -O "$stereo"
fi
sha256sum -c "$here/vision.SHA256SUMS"
