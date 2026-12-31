#!/usr/bin/env bash
# Download the SAM3 weights (transformers format) that robo/segment.py loads, and check them.
# Usage: bash download_assets.sh [modelscope|huggingface]   (default modelscope)
# The files land in checkpoints/sam3/, the default of deploy.yml's sam3_weights. They are Meta's
# SAM3 release under the SAM License (checkpoints/sam3/LICENSE). Hugging Face's facebook/sam3 is
# gated: accept its license on the model page and log in (hf auth login) first.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"

source=${1:-modelscope}
dest=checkpoints/sam3
mkdir -p "$dest"

# sha256 of the files the evaluated policy used
read -r -d '' SUMS <<'EOF' || true
bec48f70bd37bf8280a9d1ebf01642d26086f6122ba735baa08fe03c5a6e7448  LICENSE
4616385e4b21f2e5e22c875b65679185cbccfa95de42542b9166f7dc3d57160f  config.json
9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a  merges.txt
6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a  model.safetensors
6420cf2671fa9309ea95bc0144a8b9861666d1c5f43c8db09e410dacda974fce  processor_config.json
2cdb3b8331a60c92fc1e55a13e9fd61fd2293c5a51275fdcccd62b780052530e  special_tokens_map.json
6d9109cc838977f3ca94a379eec36aecc7c807e1785cd729660ca2fc0171fb35  tokenizer.json
39670ad98457fe8f14ca59f6bb74591e9fc850974380a63993e5b8ffc865baa2  tokenizer_config.json
5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363  vocab.json
EOF
files=$(awk '{print $2}' <<<"$SUMS")

# Already in place (an earlier run, or copied in): only check.
if (cd "$dest" && sha256sum -c --quiet <<<"$SUMS") >/dev/null 2>&1; then echo "[assets] SAM3 ready in $dest"; exit 0; fi

command -v uvx >/dev/null || { echo "[assets] uvx (uv) not found: https://docs.astral.sh/uv/" >&2; exit 1; }

case "$source" in
    modelscope)
        # shellcheck disable=SC2086
        uvx --from modelscope modelscope download --model facebook/sam3 $files --local_dir "$dest" ;;
    huggingface)
        # shellcheck disable=SC2086
        uvx --from huggingface_hub hf download facebook/sam3 $files --local-dir "$dest" ;;
    *)
        echo "[assets] unknown source $source (modelscope or huggingface)" >&2; exit 1 ;;
esac

(cd "$dest" && sha256sum -c --quiet <<<"$SUMS") && echo "[assets] SAM3 ready in $dest"
