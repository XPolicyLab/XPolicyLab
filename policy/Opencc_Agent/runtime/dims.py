"""Action dimensions and observation/action state schema.

The XPolicyLab standard is to read dimensions from the shared helper
``XPolicyLab.utils.process_data.get_robot_action_dim_info`` (AGENTS.md). That
module imports OpenCV at top level and resolves ``<parent-workspace>/env_cfg``,
neither of which exists in a debug-only worktree that contains just the
``XPolicyLab`` checkout. In that case we fall back to the audited dual X5
description so the adapter can still be exercised without Isaac/OpenCV.

The fallback is intentionally loud: ``resolve_action_dims`` returns the source
string so callers can log where the numbers came from.
"""

from __future__ import annotations

from collections import OrderedDict

# Audited from RoboDojo env_cfg/robot/_robot_info.json ("dual_x5") and the X5
# arm (6 joints) + scalar gripper per arm. This is a fallback only.
_FALLBACK_DIMS = {
    "arx_x5": {"arm_dim": [6, 6], "ee_dim": [1, 1]},
}


class DimResolutionError(RuntimeError):
    """Raised when neither the shared helper nor a known fallback is available."""


def resolve_action_dims(env_cfg_type, model_cfg=None):
    """Return ``(dims, batch_size, source)`` for ``env_cfg_type``.

    Preference order:
      1. an explicit ``robot_action_dim_info`` in ``model_cfg`` (tests/deploy),
      2. ``XPolicyLab.utils.process_data`` (the shared, authoritative helper),
      3. the audited dual X5 fallback table for known env_cfg types.
    """
    cfg = model_cfg or {}
    override = cfg.get("robot_action_dim_info")
    if isinstance(override, dict) and "arm_dim" in override and "ee_dim" in override:
        dims = {"arm_dim": list(override["arm_dim"]), "ee_dim": list(override["ee_dim"])}
        batch_size = int(cfg.get("batch_size", 1) or 1)
        return dims, batch_size, "model_cfg.robot_action_dim_info"

    try:
        # Imported lazily: process_data imports cv2, which debug worktrees lack.
        from XPolicyLab.utils.process_data import (  # noqa: WPS433
            get_batch_size,
            get_robot_action_dim_info,
        )

        dims = get_robot_action_dim_info(env_cfg_type)
        batch_size = int(get_batch_size(env_cfg_type))
        return {"arm_dim": list(dims["arm_dim"]), "ee_dim": list(dims["ee_dim"])}, batch_size, "process_data"
    except Exception as exc:  # cv2 missing, env_cfg missing, unknown env, ...
        reason = f"{type(exc).__name__}: {exc}"

    fallback = _FALLBACK_DIMS.get(env_cfg_type)
    if fallback is None:
        raise DimResolutionError(
            f"Cannot resolve action dims for env_cfg_type={env_cfg_type!r}; "
            f"shared helper unavailable ({reason}) and no audited fallback exists. "
            "Install the policy env with OpenCV and provide the parent-workspace env_cfg tree."
        )
    return dict(fallback), 1, f"fallback (shared helper unavailable: {reason})"


def state_schema(action_type, dims):
    """Return an ordered ``{field: width}`` schema.

    Mirrors ``process_data.get_robot_state_schema``: for ``joint`` the arm width
    is the joint count; for ``ee`` it is the fixed 7-value pose
    ``[x, y, z, qw, qx, qy, qz]``.
    """
    if action_type not in ("joint", "ee"):
        raise ValueError(f"Unsupported action_type: {action_type!r}")
    arm_dims = list(dims["arm_dim"])
    ee_dims = list(dims["ee_dim"])
    if len(arm_dims) != len(ee_dims):
        raise ValueError("arm_dim and ee_dim must have the same length")
    if len(arm_dims) not in (1, 2):
        raise ValueError(f"Only single- or dual-arm robots are supported, got {len(arm_dims)}")
    pose_widths = [7] * len(arm_dims) if action_type == "ee" else arm_dims

    if len(arm_dims) == 1:
        arm_keys = ["ee_pose"] if action_type == "ee" else ["arm_joint_state"]
        ee_keys = ["ee_joint_state"]
    else:
        arm_keys = (
            ["left_ee_pose", "right_ee_pose"]
            if action_type == "ee"
            else ["left_arm_joint_state", "right_arm_joint_state"]
        )
        ee_keys = ["left_ee_joint_state", "right_ee_joint_state"]

    schema = OrderedDict()
    for arm_key, ee_key, arm_w, ee_w in zip(arm_keys, ee_keys, pose_widths, ee_dims):
        schema[arm_key] = arm_w
        schema[ee_key] = ee_w
    return schema
