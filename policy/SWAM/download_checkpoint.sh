#!/usr/bin/env bash
set -euo pipefail
# Optional public download. Local evaluation should reuse existing weights.
target=${1:?Usage: download_checkpoint.sh OUTPUT_DIRECTORY [posttrain|pretrain]}
stage=${2:-posttrain}
case "$stage" in
    pretrain|posttrain) ;;
    *) echo 'Expected pretrain or posttrain' >&2; exit 1 ;;
esac
python - "$target" "$stage" <<'PY'
import sys
from huggingface_hub import snapshot_download
stage = sys.argv[2]
path = snapshot_download(repo_id="FreDERicia/SWAM",
    revision="ac5032420608a426176ed8de5568f7c79ad322c8",
    allow_patterns=[f"{stage}/*"], local_dir=sys.argv[1])
key = "SWAM_MODEL_PATH" if stage == "posttrain" else "SWAM_PRETRAIN_PATH"
print(f"{key}={path}/{stage}")
PY
