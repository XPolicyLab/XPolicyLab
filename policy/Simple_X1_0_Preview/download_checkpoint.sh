#!/usr/bin/env bash
set -euo pipefail
policy_dir="$(cd "$(dirname "$0")" && pwd)"
case "$#" in
    0)
        if [[ "${CHECKPOINT_SOURCE:-huggingface}" != huggingface ]]; then
            echo "For a mirror, specify its repository and immutable revision." >&2
            exit 2
        fi
        repo="${CHECKPOINT_REPO:-}"
        revision="${CHECKPOINT_REVISION:-}"
        if [[ -z "$repo" && -z "$revision" ]]; then
            repo="SimpleWorldLab/Simple-X1.0-Preview-RoboDojo"
            revision="f9784981c776c47e558964c4c2e3217b4261960f"
        elif [[ -z "$repo" || -z "$revision" ]]; then
            echo "Set both CHECKPOINT_REPO and CHECKPOINT_REVISION to override the default." >&2
            exit 2
        fi
        ;;
    2|3)
        repo="${1:?Supply a checkpoint repository}"
        revision="${2:?Supply an immutable checkpoint revision}"
        ;;
    *)
        echo "Usage: bash download_checkpoint.sh [ORG/REPO REVISION [DEST]]" >&2
        exit 2
        ;;
esac
destination="${3:-$policy_dir/checkpoints/simple-x1.0-preview-robodojo}"
mkdir -p "$destination"
python - "$repo" "$revision" "$destination" "$policy_dir/checkpoint.sha256" <<'PY'
from pathlib import Path
import sys
import os
repo, revision, destination, manifest = sys.argv[1:]
files = [s.split("  ", 1)[1] for s in Path(manifest).read_text().splitlines()]
files.extend(["README.md", "SHA256SUMS"])
source = os.environ.get("CHECKPOINT_SOURCE", "huggingface")
if source == "huggingface":
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo, revision=revision, local_dir=destination, allow_patterns=files)
elif source == "modelscope":
    from modelscope import snapshot_download
    snapshot_download(model_id=repo, revision=revision, local_dir=destination, allow_patterns=files)
else:
    raise ValueError("CHECKPOINT_SOURCE must be huggingface or modelscope")
PY
(cd "$destination" && sha256sum --strict -c "$policy_dir/checkpoint.sha256")
