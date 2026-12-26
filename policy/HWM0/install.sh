#!/usr/bin/env bash
# Install in the activated policy environment. Native extensions must match PyTorch's ABI.
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install packaging ninja psutil wheel setuptools
python -m pip install --no-build-isolation flash-attn==2.8.1 causal-conv1d==1.7.0
python -m pip install -r "$dir/requirements.txt" -e "$dir/../.."

# Import the binary extensions now so an incompatible CUDA/PyTorch wheel fails at installation.
python -c 'import torch, flash_attn, causal_conv1d, fla; from transformers import Qwen3_5ForConditionalGeneration'
