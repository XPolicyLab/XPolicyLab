#!/usr/bin/env bash
# Run in a Python 3.10 policy environment.
set -euo pipefail
source "$(dirname -- "$0")/paths.sh"
python_bin="${PYTHON_BIN:-python}"
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Use Python 3.10"'
"$python_bin" -m pip install 'pip>=24.2' 'setuptools>=68' wheel
"$python_bin" -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128 torchvision==0.26.0+cu128
"$python_bin" -m pip install -r "$source_root/requirements-train.txt" \
    -c "$source_root/environment-cu128.txt" 'msgpack-numpy>=0.4.8' 'scipy==1.15.3' 'websockets>=14' 'pydantic>=2.5' 'huggingface-hub==0.36.2'
"$python_bin" -m pip install --no-deps -e "$source_root"
"$python_bin" -m pip install --upgrade --no-deps --target "$vl_deps" 'transformers==4.57.6' 'tokenizers==0.22.2'
PYTHONPATH="$vl_deps${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" -c 'from transformers import Qwen3VLForConditionalGeneration; from xx_wam_mem.policy import get_model'
