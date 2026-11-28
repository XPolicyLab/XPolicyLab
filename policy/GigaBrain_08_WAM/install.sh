#!/bin/bash
set -euo pipefail

# Install XPolicyLab and the GigaBrain-0.8-WAM inference requirements into the active environment.
# Install the PyTorch CUDA wheel first (see README). The inference code ships in source/.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

python -m pip install -e "${XPL_ROOT}"
python -m pip install -r "${SCRIPT_DIR}/source/requirements-inference.txt"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
