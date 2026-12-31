#!/usr/bin/env bash
# Download the two pinned perception checkpoints into services/weights/ and verify their SHA-256.
# KnowinAgent has no trained policy weights; these two files are its only checkpoints.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICES_DIR="${SCRIPT_DIR}/services"

python_bin=${1:-}
if [[ -z "${python_bin}" ]]; then
    if [[ -x "${SERVICES_DIR}/.venv-moge3/bin/python" ]]; then
        python_bin="${SERVICES_DIR}/.venv-moge3/bin/python"
    else
        python_bin=python3
    fi
fi

"${python_bin}" -c 'import huggingface_hub' 2>/dev/null || {
    echo "[KnowinAgent][ERROR] ${python_bin} lacks huggingface_hub; run: ${python_bin} -m pip install huggingface_hub" >&2
    exit 1
}

cd "${SERVICES_DIR}"
"${python_bin}" - <<'PY'
from pathlib import Path

from huggingface_hub import hf_hub_download

from service_identity import verified_digest

weights = Path("weights")
weights.mkdir(exist_ok=True)
for repo, filename, rev, sha in (
    ("Ruicheng/moge-3-vitg", "model.pt", "6ef26c5a4b4148dab5ccaacdb08b72dc66380475",
     "ce7c15417e9105c2ace7b4272e2cc69e36940921211eb7fa05d4d0bb03f0a00c"),
    ("facebook/sam3", "sam3.pt", "3c879f39826c281e95690f02c7821c4de09afae7",
     "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"),
):
    dst = hf_hub_download(repo_id=repo, filename=filename, revision=rev, local_dir=weights)
    verified_digest(Path(dst), sha)
    print(f"[KnowinAgent][CHECKPOINT] {repo}@{rev[:12]} {filename} sha256 ok")
PY
