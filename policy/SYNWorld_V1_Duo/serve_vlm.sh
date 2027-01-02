#!/bin/bash
# Run in the separate SGLang environment. The policy connects over HTTP.
set -euo pipefail

if (( $# < 1 )); then
    echo "Usage: bash serve_vlm.sh <Duo directory or Hugging Face ID> [SGLang options...]" >&2
    exit 2
fi

vlm_dir="$(python - "$1" <<'PY'
import os
import sys
from pathlib import Path

name = sys.argv[1]
root = Path(name).expanduser()
if not root.is_dir():
    if name.startswith((".", "/", "~")):
        raise FileNotFoundError(root)
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(name, revision=os.getenv("HF_REVISION"), allow_patterns=["vlm/*"]))
vlm = root / "vlm"
if not (vlm / "config.json").is_file():
    raise FileNotFoundError(f"Missing Qwen4 model in {vlm}")
print(vlm)
PY
)"
shift

export SGLANG_VIT_ENABLE_CUDA_GRAPH=0
exec python -m sglang.launch_server \
    --model-path "$vlm_dir" --tokenizer-path "$vlm_dir" \
    --served-model-name SYNWorld-V1-Duo-VLM \
    --host 127.0.0.1 --port 30000 \
    --trust-remote-code --dtype bfloat16 --tp-size 1 \
    --context-length 8192 --max-running-requests 36 \
    --chunked-prefill-size 2048 --max-prefill-tokens 8192 \
    --mem-fraction-static 0.90 --cuda-graph-max-bs-decode 36 \
    --kv-cache-dtype bfloat16 --mamba-ssm-dtype bfloat16 --qsa-indexer-dtype fp8_e4m3 \
    --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
    --moe-runner-backend triton --reasoning-parser qwen4 "$@"
