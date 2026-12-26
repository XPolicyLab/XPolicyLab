# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/controller/robot_geometry.py.
# Changes: the gripper command scale is the platform's (configure_gripper, set by innerloop.base.body.use);
# RoboDojo's stays the default. The grasp point offset, the fingertip reach and the finger links are the arm model's
# (configure_arm, set by innerloop.base.body.use); the ARX X5's stay the default.
"""ARX X5 robot geometry; no motion skills or simulator imports."""
import math
import numpy as np
from typing import Any

ARMS = ("left", "right")
# X5A joint8 opens along -link6.Y; joint7 opens along +link6.Y. These
# identities travel with the wrist, independent of camera/world left and right.
POSE_FINGER_LINKS = ("link8", "link7")
#: ``gripper_bias`` in Assets/Robots/x5/robot_config.yml.
GRASP_POINT_OFFSET_M = 0.145
#: The fingertips reach this far past the grasp point along the tool axis.
FINGERTIP_REACH_M = 0.1576 - GRASP_POINT_OFFSET_M
#: ``gripper_scale`` in robot_config.yml: finger joint metres at gripper 0 and 1.
FINGER_JOINT_RANGE = (-0.01, 0.044)
FINGER_FACE_OFFSET_M = 0.0004
# Benchmark scene/default.yml: world centre z=0.740, thickness=0.050.
TABLE_SURFACE_Z = 0.765
TABLE_THICKNESS_M = 0.050
# Geometric lower bound; any future tracking/contact margin is separate.
TOOL_TABLE_GUARD_Z = TABLE_SURFACE_Z


def table_collision_cuboid(surface_z: float) -> dict:
    """Conservative XY table; surface_z is its top in the planner's base frame."""
    return {'dims': [3.0, 3.0, TABLE_THICKNESS_M],
            'pose': [0.0, 0.0, float(surface_z) - TABLE_THICKNESS_M / 2,
                     1.0, 0.0, 0.0, 0.0]}


#: The gripper command scale in force: finger joint metres at command 0 and 1, and the finger joint's own upper
#: limit (a command past it leaves the finger at the limit). RoboDojo's by default; another platform's is set once
#: per policy process by innerloop.base.body.use (RoboTwin 2.0 maps 0..1 onto -0.010..0.045 m).
_GRIPPER = {"range": FINGER_JOINT_RANGE, "finger_max": FINGER_JOINT_RANGE[1]}


def configure_gripper(command_range=FINGER_JOINT_RANGE, finger_max=None) -> dict:
    """Set the platform's gripper command scale; returns the previous one (as keyword arguments)."""
    lo, hi = (float(v) for v in command_range)
    if not hi > lo:
        raise ValueError("gripper command range must increase")
    previous = {"command_range": _GRIPPER["range"], "finger_max": _GRIPPER["finger_max"]}
    _GRIPPER.update(range=(lo, hi), finger_max=hi if finger_max is None else float(finger_max))
    return previous


#: The arm model in force: the grasp point's distance along the tool axis from the reported link, how far the
#: fingertips reach past it, and the finger links of the pose reference points. The ARX X5's by default; another
#: arm's is set once per policy process by innerloop.base.body.use (RoboVoLo: a Franka with a Robotiq 2F-85).
_ARM = {"grasp_offset": GRASP_POINT_OFFSET_M, "fingertip_reach": FINGERTIP_REACH_M, "finger_links": POSE_FINGER_LINKS}


def configure_arm(grasp_offset_m=GRASP_POINT_OFFSET_M, fingertip_reach_m=FINGERTIP_REACH_M,
                  finger_links=POSE_FINGER_LINKS) -> dict:
    """Set the arm model's grasp point offset, fingertip reach and finger links; returns the previous ones."""
    if not 0.0 < float(grasp_offset_m) < 1.0 or not 0.0 <= float(fingertip_reach_m) < 0.2 or len(finger_links) != 2:
        raise ValueError("implausible arm model")
    previous = {"grasp_offset_m": _ARM["grasp_offset"], "fingertip_reach_m": _ARM["fingertip_reach"],
                "finger_links": _ARM["finger_links"]}
    _ARM.update(grasp_offset=float(grasp_offset_m), fingertip_reach=float(fingertip_reach_m),
                finger_links=tuple(finger_links))
    return previous


def grasp_offset() -> float:
    return _ARM["grasp_offset"]


def fingertip_reach() -> float:
    return _ARM["fingertip_reach"]


def pose_finger_links() -> tuple:
    return _ARM["finger_links"]


def jaw_gap_mm(gripper: float) -> float:
    lo, hi = _GRIPPER["range"]
    finger = min(lo + float(np.clip(gripper, 0.0, 1.0)) * (hi - lo), _GRIPPER["finger_max"])
    return max(0.0, 2.0 * (finger + FINGER_FACE_OFFSET_M) * 1000.0)


def gripper_for_gap(gap_mm: float) -> float:
    lo, hi = _GRIPPER["range"]
    return float(np.clip((gap_mm / 2000.0 - FINGER_FACE_OFFSET_M - lo) / (hi - lo), 0.0, 1.0))


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat_wxyz(m: np.ndarray, reference_quaternion=None) -> np.ndarray:
    """Convert a rotation, choosing its quaternion sign near an optional reference.

    q and -q are the SAME pose. Hemisphere selection must never swap finger points
    or rotate the physical jaw by 180 degrees. Without a reference, use w >= 0.
    """
    m = np.asarray(m, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q) / np.linalg.norm(q)
    if reference_quaternion is None:
        return q * (1.0 if q[0] >= 0 else -1.0)
    reference = np.asarray(reference_quaternion, dtype=float)
    if reference.shape != (4,) or not np.isfinite(reference).all() or np.linalg.norm(reference) < 1e-12:
        raise ValueError('reference quaternion must be a finite nonzero wxyz vector')
    return -q if float(q @ reference) < 0 else q


def grasp_frame(flange_pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Grasp point and link6 rotation from a flange pose [x, y, z, qw, qx, qy, qz]."""
    pose = np.asarray(flange_pose, dtype=float).reshape(-1)
    rotation = quat_wxyz_to_matrix(pose[3:7])
    return pose[:3] + grasp_offset() * rotation[:, 0], rotation


def flange_pose(grasp_point: np.ndarray, rotation: np.ndarray, reference_quaternion=None) -> np.ndarray:
    """Flange pose [x, y, z, qw, qx, qy, qz] that puts the grasp point at ``grasp_point``."""
    position = np.asarray(grasp_point, dtype=float) - grasp_offset() * rotation[:, 0]
    return np.concatenate([position, matrix_to_quat_wxyz(rotation, reference_quaternion)])


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))
