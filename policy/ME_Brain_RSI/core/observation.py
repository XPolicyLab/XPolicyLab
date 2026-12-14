"""Select the public RoboDojo inputs used by the RGB policies."""

from collections.abc import Mapping


CAMERAS = frozenset(("cam_head", "cam_left_wrist", "cam_right_wrist"))
CAMERA_FIELDS = frozenset(("color", "shape", "intrinsic_matrix", "extrinsic_matrix", "extrinsics_matrix"))
STATE_FIELDS = frozenset(
    f"{arm}_{field}"
    for arm in ("left", "right")
    for field in ("arm_joint_state", "ee_joint_state", "ee_pose", "tcp_pose", "delta_ee_pose")
)


def restrict_public_observation(observation):
    """Copy the allowed mappings without changing RGB or robot state values."""
    cameras = observation.get("vision", {})
    vision = {}
    for name in cameras:
        if name not in CAMERAS:
            continue
        frame = cameras[name]
        if isinstance(frame, Mapping) and "color" in frame:
            vision[name] = {key: frame[key] for key in frame if key in CAMERA_FIELDS}
    robot = observation.get("state", {})
    state = {key: robot[key] for key in robot if key in STATE_FIELDS}
    result = {"vision": vision, "state": state}
    for key in ("instruction", "instructions"):
        text = observation.get(key)
        if isinstance(text, str) or (
            isinstance(text, (list, tuple)) and all(isinstance(item, str) for item in text)
        ):
            result[key] = text
    return result
