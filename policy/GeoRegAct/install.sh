#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${SLA_ROOT:?Set SLA_ROOT to the absolute path of the downloaded SLA directory}"
: "${CONDA_PREFIX:?Activate a fresh Python 3.11 Conda environment first}"
[[ -f "$SLA_ROOT/src/openpi/external_config/train_robodojo_real_slavae.py" ]]
python -c 'import sys; assert sys.version_info[:2] == (3, 11)'
# Keep the SLA environment isolated from the client environment.
(cd "$SLA_ROOT" && GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.11 --no-dev --no-install-project)
uv pip install --python "$SLA_ROOT/.venv/bin/python" --no-deps msgpack-numpy==0.4.8
python -m pip install -e "$here/../.."
source "$here/runtime.sh"
python -c 'from openpi.training import config; assert config.get_config("train_robodojo_real_slavae").use_slavae'
echo "Source runtime.sh in this Conda environment before evaluation."
