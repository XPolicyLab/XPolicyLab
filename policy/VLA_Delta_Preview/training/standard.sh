# Shared argument handling for the XPolicyLab positional entry points.
# The calling script sets here to its absolute policy directory.
if [[ "$1" != RoboDojo || "${3:-}" != arx_x5 || "${4:-}" != ee ||
      ! "${2:-}" =~ ^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$ ]]; then
    echo "Expected RoboDojo <ckpt_name> arx_x5 ee" >&2
    exit 2
fi
run_name() {
    PYTHONPATH="$here/../../utils${PYTHONPATH:+:$PYTHONPATH}" python - "$@" <<'PY'
import sys
from checkpoint_resolver import build_run_dir_name
keys = ("bench_name", "ckpt_name", "env_cfg_type", "action_type", "seed")
print(build_run_dir_name(dict(zip(keys, sys.argv[1:])), include_seed=len(sys.argv) == 6))
PY
}
