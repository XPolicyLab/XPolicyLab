#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 || "${1:-}" == "--help" ]]; then
    echo "Usage: bash download_checkpoints.sh <sam3-checkpoint-directory>"
    [[ "${1:-}" == "--help" ]] && exit 0
    exit 2
fi
hf download facebook/sam3 sam3.pt --local-dir "$1"
cd -- "$1"
sha256sum --check <<< "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e  sam3.pt"
