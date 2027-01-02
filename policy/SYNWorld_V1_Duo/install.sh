#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

with_vlm=false
policy_args=()
for arg in "$@"; do
    if [[ "$arg" == --with-vlm ]]; then
        with_vlm=true
    else
        policy_args+=("$arg")
    fi
done
uv sync --locked --python 3.14 "${policy_args[@]}"

# Keep SGLang and its CUDA dependencies out of the policy environment.
if [[ "$with_vlm" == true ]]; then
    if [[ ! -x .venv-vlm/bin/python ]]; then
        uv venv --no-project --python 3.12 .venv-vlm
    fi
    uv pip install --python .venv-vlm/bin/python \
        "sglang @ git+https://github.com/sgl-project/sglang.git@b69214f35e86050e9e7663fefb0836c2b630b323#subdirectory=python"
fi
