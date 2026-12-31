#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python_bin=${PYTHON:-python3.12}
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Python 3.12 is required for CUDA lock compatibility"'

for svc in moge3 sam3; do
    env_dir=".venv-${svc}"
    "$python_bin" -m venv "$env_dir"
    "$env_dir/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 torchvision==0.24.1
    if [[ "$svc" == "moge3" ]]; then
        "$env_dir/bin/python" -m pip install -r requirements-moge3.lock.txt
        "$env_dir/bin/python" -c 'from moge.model.v3 import MoGeModel'
    else
        "$env_dir/bin/python" -m pip install -r requirements-sam3.txt
        "$env_dir/bin/python" -c 'from sam3.model_builder import build_sam3_image_model; from sam3.model.sam3_image_processor import Sam3Processor'
    fi
done

if [[ "${1:-}" == "--fetch-weights" ]]; then
    bash ../download_checkpoint.sh "$(pwd)/.venv-moge3/bin/python"
fi
