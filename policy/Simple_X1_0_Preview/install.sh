#!/usr/bin/env bash
set -euo pipefail
xpl_root="$(cd "$(dirname "$0")/../.." && pwd)"
py_tag="$(python -c 'import sys; print("cp%d%d" % sys.version_info[:2])')"
case "$py_tag" in
  cp311) wheel_sha=b872d04d98c80856fd897660eac7129cc2ab51db9694530ce0cd24e1b57200fe ;;
  cp312) wheel_sha=8e81f8c76435ad31aa41edc6c0c9d26de971a293b190183d2816da71547614d7 ;;
  *) echo "Use Python 3.11 or 3.12 on Linux x86_64." >&2; exit 2 ;;
esac
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchvision==0.25.0
wheel="causal_conv1d-1.7.0%2Bcu12torch2.10cxx11abiTRUE-${py_tag}-${py_tag}-linux_x86_64.whl"
python -m pip install -e "$xpl_root" transformers==5.8.1 tokenizers==0.22.1 \
    flash-linear-attention==0.5.1 fla-core==0.5.1 omegaconf==2.3.0 scipy==1.17.1 \
    numpy==1.26.4 opencv-python-headless==4.11.0.86 pillow==12.0.0 einops \
    accelerate==1.13.0 huggingface_hub==1.32.0 websockets==15.0.1 \
    "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/${wheel}#sha256=${wheel_sha}"
