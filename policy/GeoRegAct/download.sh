#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dest=${1:?Usage: bash download.sh DEST [HF_REVISION]}
rev=${2:-main}
repo=${GEOREGACT_REPO:-hanghang04/GeoRegAct}
if [[ "$rev" != --verify-only ]]; then
    python - "$repo" "$rev" "$dest" "$here" <<'PY'
from pathlib import Path
import sys

from huggingface_hub import snapshot_download

repo, revision, dest, here = sys.argv[1:]
files = []
for manifest, prefix in [("runtime.sha256", ""), ("weights.sha256", "49999/")]:
    for entry in (Path(here) / manifest).read_text().splitlines():
        files.append(prefix + entry.split("  ", 1)[1])
snapshot_download(repo_id=repo, revision=revision, local_dir=dest, allow_patterns=files)
PY
fi
(cd "$dest" && sha256sum --quiet -c "$here/runtime.sha256")
(cd "$dest/49999" && sha256sum --quiet -c "$here/weights.sha256")
echo "Verified GeoRegAct runtime and checkpoint 49999."
