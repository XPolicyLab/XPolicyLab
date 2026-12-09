#!/usr/bin/env bash
# Shared naming and recipe selection for the standard positional entry points.
motubrain_paths() {
    local repo_root workspace robot="$3"
    repo_root="$(cd "${policy_dir}/../.." && pwd)"
    workspace="$(dirname "${repo_root}")"
    export PYTHONPATH="${workspace}${PYTHONPATH:+:${PYTHONPATH}}"
    case "$1:$3:$4" in
        RoboDojo:arx_x5:joint) recipe=robodojo_arx_x5 ;;
        RoboTwin:aloha_agilex:ee) recipe=robotwin_aloha_ee ;;
        *) echo "Unsupported benchmark/robot/action: $1/$3/$4" >&2; return 2 ;;
    esac
    recipe="${MOTUBRAIN_RECIPE:-${recipe}}"
    if [[ -n "${5:-}" ]]; then
        # Validate the training robot registry through the project's shell entry.
        bash "${repo_root}/utils/get_action_dim.sh" "${workspace}" "${robot}" >/dev/null
    fi
    run_name="$(python - "$@" <<'PY'
import sys
from XPolicyLab.utils.checkpoint_resolver import build_run_dir_name, ckpt_name_is_path

bench, ckpt, robot, action, *seed = sys.argv[1:]
if ckpt_name_is_path(ckpt):
    sys.exit("Use a checkpoint run name; pass initialization through --init.")
print(build_run_dir_name(dict(bench_name=bench, ckpt_name=ckpt, env_cfg_type=robot,
                              action_type=action, seed=seed[0] if seed else None),
                         include_seed=bool(seed)))
PY
)"
}
