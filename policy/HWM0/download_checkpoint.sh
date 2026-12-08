#!/usr/bin/env bash
# The model repository and immutable revision are supplied by the release.
set -euo pipefail
if [[ $# != 3 || ! "$2" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Usage: $0 HF_MODEL_REPO FULL_COMMIT_SHA EMPTY_DESTINATION" >&2
    exit 2
fi
if [[ -e "$3" ]]; then echo "Destination must be new: $3" >&2; exit 2; fi
hf download "$1" --revision "$2" --local-dir "$3" \
    --include config.json model.safetensors SHA256SUMS 'vae/*' 'planner/*' 'text_encoder/*'
(cd "$3" && sha256sum --strict -c SHA256SUMS)
