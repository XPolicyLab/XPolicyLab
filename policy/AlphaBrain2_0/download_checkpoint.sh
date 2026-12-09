#!/usr/bin/env bash
set -euo pipefail
repo_id=${1:-AlphaBrain2/AlphaBrain2_0-RoboTwin-preview1209}
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
destination=${2:-"$policy_dir/checkpoints/robotwin"}
revision=${3:-main}
hf download "$repo_id" --revision "$revision" --local-dir "$destination" \
    --include model.safetensors normalization.json 'processor/*'
