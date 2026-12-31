#!/bin/bash
set -euo pipefail

# Download the RoboDojo checkpoint used for the leaderboard entry into checkpoints/<ckpt_name>/.
# Usage: bash download_checkpoint.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Hugging Face repository holding config.yaml, diffusion_pytorch_model-0000N-of-00003.safetensors (+ index),
# normalization_stats.npy and tokenizer/.
HF_REPO_ID="${GWP_HF_REPO_ID:-open-gigaai/GigaBrain-0.8-WAM-RoboDojo-Sim}"
HF_REVISION="${GWP_HF_REVISION:-main}"
ckpt_name="${HF_REPO_ID##*/}"

target="${SCRIPT_DIR}/checkpoints/${ckpt_name}"
mkdir -p "${target}"
python -m pip install -q "huggingface_hub>=0.24"
python - "$HF_REPO_ID" "$HF_REVISION" "$target" <<'EOF'
import sys
from huggingface_hub import snapshot_download

repo, revision, target = sys.argv[1:4]
snapshot_download(repo_id=repo, revision=revision, local_dir=target)
EOF

for item in config.yaml normalization_stats.npy tokenizer diffusion_pytorch_model.safetensors.index.json; do
    [[ -e "${target}/${item}" ]] || { echo "Missing ${item} in ${target}" >&2; exit 1; }
done
ls "${target}"/diffusion_pytorch_model-*.safetensors >/dev/null
echo "Checkpoint ready: ${target} (ckpt_name=${ckpt_name})"
