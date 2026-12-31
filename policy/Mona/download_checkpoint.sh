#!/usr/bin/env bash
# Copyright (C) 2026 Ola Dimensions.
# Licensed under Apache-2.0.

set -euo pipefail

if (( $# != 0 && $# != 2 )); then
    echo "Usage: $0 [<hugging-face-model-id> <revision>]" >&2
    exit 2
fi

repo="${1:-OlaDimensions/Mona}"
revision="${2:-476c94fead782aed5150389f6ac4c939344e7b28}"

cd "$(dirname "${BASH_SOURCE[0]}")"
manifest="$PWD/SHA256SUMS"
mkdir -p checkpoints
target=checkpoints/release
if [[ -e "$target" || -L "$target" ]]; then
    echo "Checking the existing checkpoint in $target" >&2
    (cd "$target" && sha256sum -c "$manifest")
    exit
fi

# Publish both files together only after the release hashes match.
stage="$(mktemp -d checkpoints/.download.XXXXXXXX)"
trap 'rm -rf -- "$stage"' EXIT
hf download "$repo" runtime.json weights.safetensors --revision "$revision" --local-dir "$stage"
(cd "$stage" && sha256sum -c "$manifest")
python -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' "$stage" "$target"
