#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 9 || ${5} != joint ]]; then
    echo 'Expected XPolicyLab policy-server arguments with action_type=joint.' >&2
    exit 2
fi
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="${XPOLICYLAB_ROOT:-$(cd "$script_dir/../.." && pwd)}"
profile="${LONGMECH_DEPLOY_CONFIG:-$script_dir/deploy.yml}"
policy_env="$8"
port="$9"
host="${10:-127.0.0.1}"

if [[ -n "$policy_env" && "$policy_env" != current ]]; then
    if [[ "$policy_env" == /* ]]; then
        export PATH="$policy_env/bin:$PATH"
        export VIRTUAL_ENV="$policy_env"
    elif command -v conda >/dev/null 2>&1; then
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate "$policy_env"
    fi
fi
if [[ -z "${SAM3_CHECKPOINT_PATH:-}" && -f "$script_dir/checkpoints/sam3.pt" ]]; then
    export SAM3_CHECKPOINT_PATH="$script_dir/checkpoints/sam3.pt"
fi
eval_env_lc="${EVAL_ENV_TYPE:-sim}"
eval_env_lc="${eval_env_lc,,}"
if [[ "$eval_env_lc" != debug ]]; then
    export EVAL_ENV_TYPE="$eval_env_lc"
    export LONGMECH_REQUIRE_FREEZE="${LONGMECH_REQUIRE_FREEZE:-1}"
    export LONGMECH_RESULT_DIR="${LONGMECH_RESULT_DIR:-$script_dir/results}"
    mkdir -p "$LONGMECH_RESULT_DIR"
    export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
    export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
    export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
    export LONGMECH_PICTURES_BEHIND="${LONGMECH_PICTURES_BEHIND:-0}"
    export LONGMECH_API_KEY_ENV="${LONGMECH_API_KEY_ENV:-OPENAI_API_KEY}"
    eval "$(python - "$profile" <<'PY'
import os, shlex, sys, yaml
with open(sys.argv[1], encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh) or {}
pinned = (cfg.get("freeze") or {}).get("pinned_env") or {}
for k, v in pinned.items():
    if k not in os.environ:
        print(f"export {k}={shlex.quote(str(v))}")
PY
)"
fi
export PYTHONPATH="$(dirname "$xpl_root"):$xpl_root${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$7"
exec python -u "$xpl_root/setup_policy_server.py" \
    --config-path "$profile" --protocol ws --host "$host" --port "$port"
