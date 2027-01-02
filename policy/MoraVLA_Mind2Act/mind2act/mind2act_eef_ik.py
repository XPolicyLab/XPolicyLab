"""Convert Mind2Act world TCP chunks to the evaluator's joint14 interface."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .mind2act_x5_kinematics import X5Kinematics

TCP_IN_FLANGE_M = np.array([0.145, 0.0, 0.0])
ARMS = ("left", "right")
POSITION_TOLERANCE_M = 0.005
ROTATION_TOLERANCE_RAD = 0.08


def rotation_from_wxyz(quaternion):
    return Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]])


def tcp_target(block):
    """Use the checkpoint's two rotation columns and trained +X tool axis."""
    x, y = block[3:6].copy(), block[6:9].copy()
    x_norm = np.linalg.norm(x)
    if x_norm < 1e-6:
        raise ValueError("predicted TCP has a degenerate first rotation column")
    x /= x_norm
    y -= np.dot(y, x) * x
    y_norm = np.linalg.norm(y)
    if y_norm < 1e-6:
        raise ValueError("predicted TCP has collinear rotation columns")
    y /= y_norm
    rotation = Rotation.from_matrix(np.column_stack((x, y, np.cross(x, y))))
    return block[:3] - rotation.apply(TCP_IN_FLANGE_M), rotation


class EefIK:
    def __init__(self, urdf):
        self.urdf = Path(urdf)
        tree = ET.parse(self.urdf)
        limits = [tree.find(f"joint[@name='joint{n}']/limit") for n in range(1, 7)]
        self.low = np.array([float(l.attrib["lower"]) for l in limits])
        self.high = np.array([float(l.attrib["upper"]) for l in limits])
        if not np.all(np.isfinite([self.low, self.high])) or np.any(self.low >= self.high):
            raise ValueError("official X5 joint limits must be finite and ordered")

    @staticmethod
    def _joint_distance(kinematics, arm, q, goal):
        actual = kinematics.flange_pose(arm, q)
        position, rotation = goal
        rotation_error = (rotation.inv() * rotation_from_wxyz(actual[3:])).as_rotvec()
        return actual[:3] - position, rotation_error

    def convert(self, tcp_chunk, measured, mounts):
        tcp_chunk = np.asarray(tcp_chunk, dtype=np.float64)
        if tcp_chunk.ndim != 2 or tcp_chunk.shape[1] != 20 or not np.isfinite(tcp_chunk).all():
            raise ValueError(f"expected a finite T x 20 TCP chunk, got {tcp_chunk.shape}")
        kin = X5Kinematics(self.urdf, mounts, strict=True)
        output = np.empty((len(tcp_chunk), 14), dtype=np.float32)
        reports = {}
        for index, arm in enumerate(ARMS):
            q = np.asarray(measured[f"{arm}_arm_joint_state"], dtype=np.float64)
            tcp = np.asarray(measured[f"{arm}_ee_pose"], dtype=np.float64)
            rotation = rotation_from_wxyz(tcp[3:])
            observed_goal = tcp[:3] - rotation.apply(TCP_IN_FLANGE_M), rotation
            pos, rot = self._joint_distance(kin, arm, q, observed_goal)
            if np.linalg.norm(pos) > POSITION_TOLERANCE_M or np.linalg.norm(rot) > ROTATION_TOLERANCE_RAD:
                raise ValueError(
                    f"{arm} observed flange/FK mismatch: {np.linalg.norm(pos):.6f} m, "
                    f"{np.linalg.norm(rot):.6f} rad"
                )
            q = np.clip(q, self.low, self.high)
            holds = 0
            max_position_error = 0.0
            max_rotation_error = 0.0
            gripper = float(np.asarray(measured[f"{arm}_ee_joint_state"]).reshape(-1)[0])
            for step, row in enumerate(tcp_chunk[:, index * 10 : (index + 1) * 10]):
                try:
                    goal = tcp_target(row)
                except ValueError:
                    goal = None
                solved = False
                if goal is not None:

                    def residual(candidate):
                        pos_error, rot_error = self._joint_distance(kin, arm, candidate, goal)
                        return np.r_[pos_error, TCP_IN_FLANGE_M[0] * rot_error]

                    solution = least_squares(
                        residual,
                        q,
                        bounds=(self.low, self.high),
                        max_nfev=28,
                        ftol=1e-6,
                        xtol=1e-6,
                        gtol=1e-6,
                    )
                    pos, rot = self._joint_distance(kin, arm, solution.x, goal)
                    pos_error, rot_error = np.linalg.norm(pos), np.linalg.norm(rot)
                    max_position_error = max(max_position_error, float(pos_error))
                    max_rotation_error = max(max_rotation_error, float(rot_error))
                    solved = pos_error <= POSITION_TOLERANCE_M and rot_error <= ROTATION_TOLERANCE_RAD
                    if solved:
                        q = solution.x
                        gripper = float(np.clip(row[9], 0.0, 1.0))
                holds += int(not solved)
                offset = index * 7
                output[step, offset : offset + 6] = q
                output[step, offset + 6] = gripper
            reports[arm] = dict(
                held_rows=holds,
                rows=len(tcp_chunk),
                max_position_error_m=max_position_error,
                max_rotation_error_rad=max_rotation_error,
            )
        return output, reports
