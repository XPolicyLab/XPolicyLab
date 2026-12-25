#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
modelscope-hub download hahacjx/VLA-Delta-0.5-Preview \
    model.pt inference.json --revision d4a202aa5c6a4ff4cedda442ff94afa387e20161 --local-dir checkpoints/VLA-Delta-0.5-Preview-Robodojo
cd checkpoints/VLA-Delta-0.5-Preview-Robodojo
sha256sum -c - <<'DIGESTS'
62f0656cf345cd1d6dc51f426c7fe9c2b8d09dc82d5cfc70e63ad0bcf466b91c  model.pt
1101a217e340f86b74664731d182e988a6d589948cb0b3fc1188073be8941eab  inference.json
DIGESTS
