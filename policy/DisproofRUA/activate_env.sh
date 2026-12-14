#!/usr/bin/env bash
# Source with the Conda environment name or absolute virtualenv directory.
if [[ "$1" = /* && -x "$1/bin/python" && ! -d "$1/conda-meta" ]]; then
    export PATH="$1/bin:$PATH"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$1"
fi
