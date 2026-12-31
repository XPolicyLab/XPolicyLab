#!/bin/bash
# Each side can select a named Conda environment or an existing venv directory.
activate_environment() {
    if [[ -x "$1/bin/python" ]]; then
        export PATH="$1/bin:$PATH"
    else
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate "$1"
    fi
}
