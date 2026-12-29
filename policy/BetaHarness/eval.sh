#!/bin/bash
set -euo pipefail
if [[ $# != 10 ]]; then
    echo 'usage: eval.sh bench task checkpoint env_cfg action seed policy_gpu env_gpu policy_conda env_conda' >&2
    exit 2
fi
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="$(cd "${policy_dir}/../.." && pwd)"
if [[ "${9}" == /* && -x "${9}" && -f "${9}" ]]; then
    policy_python="${9}"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${9}"
    policy_python="$(command -v python)"
fi
export PYTHONPATH="${xpl_root}:${xpl_root}/..${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES="${7}"
export BETAHARNESS_PUBLIC_POLL=1
umask 077
exec "${policy_python}" -u "${policy_dir}/episode_launcher.py" "$@"
