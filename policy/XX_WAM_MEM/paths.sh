#!/usr/bin/env bash
policy_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "$policy_dir/../.." && pwd)"
if [[ -f "$project_dir/setup_policy_server.py" ]]; then
    xpl_root="$project_dir"
    source_root="${EFFECTWAM_SOURCE:-$policy_dir/upstream}"
else
    xpl_root="${EFFECTWAM_XPL_ROOT:-$project_dir/third_party/RoboDojo/XPolicyLab}"
    source_root="${EFFECTWAM_SOURCE:-$project_dir}"
fi
asset_root="${EFFECTWAM_ASSETS:-$policy_dir/checkpoints/s020000}"
bundle="$asset_root/weights/robodojo_joint_xx_open_rynnbrain_20K_44nodes_261123_s020000"
vl_deps="${XX_WAM_MEM_RYNNBRAIN_DEPS:-$policy_dir/.venv/rynnbrain-deps}"
