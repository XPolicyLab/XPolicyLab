"""X5 registered grasp-site FK and native IK conversion; world metres and wxyz."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# FK and bounded edits adapted from GPT-as-Policy 8f3d362;
# see SOURCE.md and UPSTREAM_LICENSE.


GRASP_SITE_URDF = Path(__file__).with_name("x5_grasp_site.urdf")
GRASP_SITE_DESCRIPTION = (
    "Nominal center between the two distal inner finger-pad area centroids; "
    "fixed to link6, not the fingertip or an object contact estimate. "
    "Local +X points toward the fingertips, fingers close along +/-Y, +Z completes "
    "the right-handed frame. Positions are metres and quaternions are wxyz. "
    "Calibrated tool openings use metres; native gripper values remain normalized 0 closed, 1 open. Neither is a contact sensor."
)


def grasp_site_definition():
    root = ET.parse(GRASP_SITE_URDF).getroot()
    joint = root.find("joint")
    origin = joint.find("origin")
    t = np.eye(4)
    t[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
    t[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
    return joint.find("parent").get("link"), joint.find("child").get("link"), t


NATIVE_FRAME, GRASP_SITE, T_NATIVE_FROM_GRASP = grasp_site_definition()
T_GRASP_FROM_NATIVE = np.linalg.inv(T_NATIVE_FROM_GRASP)


def grasp_pose(native_pose):
    return pose(transform(native_pose[:3], native_pose[3:]) @ T_NATIVE_FROM_GRASP)


def native_pose(position, quaternion):
    return pose_vector(transform(position, quaternion) @ T_GRASP_FROM_NATIVE)


def transform(position, quaternion_wxyz):
    q = np.asarray(quaternion_wxyz, float)
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    t[:3, 3] = position
    return t


def pose_vector(t):
    q = Rotation.from_matrix(t[:3, :3]).as_quat()
    return np.concatenate((t[:3, 3], q[3:], q[:3]))


def pose(t):
    q = Rotation.from_matrix(t[:3, :3]).as_quat()
    return {"position": t[:3, 3].tolist(), "quaternion_wxyz": q[[3, 0, 1, 2]].tolist()}



# Robot-only URDF FK; no planning or scene truth.
class ArmFK:
    def __init__(self, urdf, joint_names, base="base_link", tip="link6", *, extension=None):
        self.names = list(joint_names)
        root = ET.parse(urdf).getroot()
        if extension is not None:
            extra = ET.parse(extension).getroot()
            existing = {element.get("name") for element in root}
            if any(element.get("name") in existing for element in extra):
                raise ValueError("Grasp-site extension conflicts with native URDF")
            root.extend(extra)
        edges = {j.find("child").get("link"): j for j in root.findall("joint")}
        self.chain = []
        visited = set()
        while tip != base:
            if tip in visited or tip not in edges:
                raise ValueError("URDF has no valid root-to-tip chain")
            visited.add(tip)
            j = edges[tip]
            origin = j.find("origin")
            xyz = (np.fromstring(origin.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3))
            rpy = (np.fromstring(origin.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3))
            t = np.eye(4)
            t[:3, :3], t[:3, 3] = Rotation.from_euler("xyz", rpy).as_matrix(), xyz
            axis = j.find("axis")
            axis = (np.fromstring(axis.get("xyz"), sep=" ") if axis is not None else np.array([1.0, 0, 0]))
            self.chain.insert(0, (j.get("name"), j.get("type"), t, axis))
            tip = j.find("parent").get("link")
        moving = [n for n, kind, _, _ in self.chain if kind != "fixed"]
        if set(moving) != set(self.names):
            raise ValueError(f"URDF chain/arm joint mismatch: {moving}, {self.names}")

    def matrix(self, q):
        q = np.asarray(q, float)
        if q.shape != (len(self.names),) or not np.isfinite(q).all():
            raise ValueError("Invalid arm joint vector")
        indices, axes = self._batch_chain
        identity = np.eye(4)
        motion = identity.copy()
        t = identity
        if indices:
            rotations = iter(Rotation.from_rotvec(q[indices, None] * axes).as_matrix())
        for _, kind, origin, _ in self.chain:
            if kind == "fixed":
                t = t @ origin @ identity
            else:
                motion[:3, :3] = next(rotations)
                t = t @ origin @ motion
        return t

    @cached_property
    def _batch_chain(self):
        moving = [(self.names.index(name), axis) for name, kind, _, axis in self.chain if kind != "fixed"]
        if any(kind not in ("fixed", "revolute", "continuous") for _, kind, _, _ in self.chain):
            raise ValueError("Only fixed/revolute arm chain supported")
        return [index for index, _ in moving], np.asarray([axis for _, axis in moving]).reshape(-1, 3)

    def matrices(self, joints):
        """Evaluate independent FK probes with the same products and rotations as matrix()."""
        joints = np.asarray(joints, float)
        if joints.ndim != 2 or joints.shape[1] != len(self.names) or not np.isfinite(joints).all():
            raise ValueError("Invalid batch of arm joint vectors")
        indices, axes = self._batch_chain
        identity = np.eye(4)
        poses = np.broadcast_to(identity, (len(joints), 4, 4))
        if not len(joints):
            return poses.copy()
        motion = poses.copy()
        if indices:
            vectors = joints[:, indices, None] * axes
            rotations = Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix()
            rotations = rotations.reshape(len(joints), len(indices), 3, 3)
        joint = 0
        for _, kind, origin, _ in self.chain:
            if kind == "fixed":
                poses = poses @ origin @ identity
            else:
                motion[:, :3, :3] = rotations[:, joint]
                poses = poses @ origin @ motion
                joint += 1
        return poses


class DualKinematics:
    def __init__(self, robots):
        self.robots = robots
        self.roots = {}
        self.native_fk = {
            arm: ArmFK(r.urdf_path, r.arm_joints_name, r.base_link, r.ee_link_name)
            for arm, r in self.robots.items()
        }

        self.fk = {
            arm: ArmFK(r.urdf_path, r.arm_joints_name, r.base_link, GRASP_SITE, extension=GRASP_SITE_URDF)
            for arm, r in self.robots.items()
        }

    def update(self, state):
        for arm, x in (("left", -.30), ("right", .30)):
            q, ee = state[f"{arm}_arm_joint_state"], state[f"{arm}_ee_pose"]
            root = transform(ee[:3], ee[3:]) @ np.linalg.inv(self.native_fk[arm].matrix(q))
            if np.linalg.norm(root[:3, 3] - [x, -.45, .765]) > .005:
                raise ValueError(f"{arm} X5 root outside the 5 mm calibration tolerance")
            if arm not in self.roots:
                # The X5 bases are fixed and level. Reject sub-microradian FK tilt at reset.
                if np.linalg.norm(root[2, :2]) < 1e-6:
                    yaw = np.arctan2(root[1, 0], root[0, 0])
                    root[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
                self.roots[arm] = root
        self.state = state

    def root(self, arm):
        return self.roots[arm]

    def check(self):
        checks = {}
        for arm in self.robots:
            q = self.state[f"{arm}_arm_joint_state"]
            predicted = self.root(arm) @ self.native_fk[arm].matrix(q)
            measured = self.state[f"{arm}_ee_pose"]
            error = np.linalg.norm(predicted[:3, 3] - measured[:3])
            angle = Rotation.from_matrix(
                predicted[:3, :3] @ transform(measured[:3], measured[3:])[:3, :3].T
            ).magnitude()
            checks[arm] = {
                "position_error_m": float(error),
                "rotation_error_rad": float(angle),
                "passed": bool(error < 0.002 and angle < 0.01),
            }
        if not all(c["passed"] for c in checks.values()):
            raise ValueError(f"Robot FK does not match measured link6: {checks}")
        return {"arms": checks, "passed": True, "physical_steps": 0}

    def preview(self, actions):
        a = np.asarray(actions)
        if a.ndim != 2 or a.shape[1] != 14 or not 1 <= len(a) <= 50 or not np.isfinite(a).all():
            raise ValueError("Expected 1..50 dual X5 joint targets of width 14")
        checks = self.check()
        roots = {arm: self.root(arm) for arm in ("left", "right")}
        trajectory = [
            dict(
                index=i,
                **{
                    arm: dict(
                        **pose(roots[arm] @ self.fk[arm].matrix(row[offset : offset + 6])),
                        gripper_closed=bool(row[offset + 6] < 0.5),
                        gripper_opening=float(row[offset + 6]),
                    )
                    for arm, offset in (("left", 0), ("right", 7))
                },
            )
            for i, row in enumerate(a)
        ]
        return {
            "trajectory": trajectory,
            "measured_fk_check": checks,
            "physical_steps": 0,
            "frame": "environment_origin",
            "control_frames": {arm: GRASP_SITE for arm in self.robots},
            "interpretation": "kinematic_targets_not_object_future",
        }
