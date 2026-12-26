#!/usr/bin/env bash
# Copyright (C) 2026 Ola Dimensions.
# Licensed under Apache-2.0.

set -euo pipefail

XPL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.7.1 torchvision==0.22.1
python -m pip install -e "$XPL_ROOT" \
    numpy==2.2.6 scipy==1.14.1 Pillow==11.3.0 \
    transformers==4.57.1 safetensors==0.8.0 liger-kernel==0.6.5 \
    packaging psutil ninja wheel setuptools
# FlashAttention's build imports the installed CUDA-enabled PyTorch.
python -m pip install --no-build-isolation flash-attn==2.8.3
python -m pip check
