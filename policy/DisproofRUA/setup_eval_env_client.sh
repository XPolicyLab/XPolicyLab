#!/usr/bin/env bash
set -euo pipefail
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="$(cd "$policy_dir/../.." && pwd)"
robodojo_root="$(dirname "$xpl_root")"
[[ "$1" == RoboDojo ]]
source "$policy_dir/activate_env.sh" "$8"
case "${EVAL_ENV_TYPE:-sim}" in
    sim)
        exec bash "$robodojo_root/scripts/robodojo.sh" client --task "$2" --policy-name DisproofRUA             --policy-host "${11:-localhost}" --policy-port "${10}" --env-cfg "$4" --action-type "$5"             --ckpt "$3" --seed "$6" --env-gpu "$7"
        ;;
    debug)
        export PYTHONPATH="$robodojo_root:$xpl_root${PYTHONPATH:+:$PYTHONPATH}"
        exec python -m XPolicyLab.policy.DisproofRUA.debug_smoke client "$2" "$4" "$5" "${10}" "${11:-localhost}"
        ;;
    *) echo "DisproofRUA supports RoboDojo sim and protocol debug only." >&2; exit 2 ;;
esac
