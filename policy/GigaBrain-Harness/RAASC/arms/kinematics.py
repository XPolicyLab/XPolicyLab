"""Forward kinematics of one X5 arm from its URDF (base_link, six revolute joints, wrist link6), and the diagonal of its
joint-space mass matrix from the URDF's <inertial> tags."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

import numpy as np

from ..core.frames import axis_rotation, fixed_axis_rotation, make_pose
from .workcell import DOJO, Workcell


@dataclass(frozen=True)
class JointSpec:
    name: str
    parent: str
    child: str
    kind: str
    origin: np.ndarray  #: parent link -> joint frame at angle 0
    axis: np.ndarray  #: unit vector in the joint frame
    upper: float = 0.0  #: the <limit upper=...> (0 when none)

    #: whether the joint turns (revolute or continuous): the arm's chain is made of these
    turning = property(lambda spec: spec.kind in ("revolute", "continuous"))


@dataclass(frozen=True)
class Inertial:
    """One link's <inertial>: mass (kg), link frame -> centre-of-mass frame, inertia tensor about the centre of mass (kg m^2)."""

    mass: float
    origin: np.ndarray
    tensor: np.ndarray


def _numbers(element, attribute: str, default: str) -> list[float]:
    text = default if element is None else element.get(attribute, default)
    return [float(v) for v in text.split()]


def _joint_spec(node) -> JointSpec:
    origin, axis_node = node.find("origin"), node.find("axis")
    axis = np.array([1.0, 0.0, 0.0])
    if axis_node is not None:
        axis = np.array(_numbers(axis_node, "xyz", ""))
        axis = axis / np.linalg.norm(axis)
    pose = make_pose(fixed_axis_rotation(*_numbers(origin, "rpy", "0 0 0")), _numbers(origin, "xyz", "0 0 0"))
    limit = node.find("limit")
    upper = float(limit.get("upper", "0")) if limit is not None else 0.0
    return JointSpec(node.get("name"), node.find("parent").get("link"), node.find("child").get("link"), node.get("type"), pose, axis,
                     upper)


def _inertial(node) -> Inertial | None:
    found = node.find("inertial")
    if found is None:
        return None
    origin, tensor = found.find("origin"), found.find("inertia")
    pose = make_pose(fixed_axis_rotation(*_numbers(origin, "rpy", "0 0 0")), _numbers(origin, "xyz", "0 0 0"))
    xx, xy, xz, yy, yz, zz = (float(tensor.get(k, "0")) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"))
    return Inertial(float(found.find("mass").get("value")), pose, np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]))


@lru_cache(maxsize=4)
def urdf_inertials(path: Path = DOJO.urdf) -> dict[str, Inertial]:
    """Every link's <inertial> by link name (links without one are left out)."""
    links = ((node.get("name"), _inertial(node)) for node in ET.parse(path).getroot().findall("link"))
    return {name: inertial for name, inertial in links if inertial is not None}


def _carried(tip: str, path: Path) -> list[tuple[str, np.ndarray]]:
    """(link, tip frame -> link frame) of every link that rides on ``tip`` through fixed or prismatic joints (the fingers, the
    wrist camera).  A prismatic joint is taken at its upper limit: the fingers open, as x5.py's init_state (joint7/8 = 0.044)."""
    found, todo = [], [(tip, np.eye(4))]
    while todo:
        link, pose = todo.pop()
        for joint in urdf_joints(path).values():
            if joint.parent != link or joint.kind not in ("fixed", "prismatic"):
                continue
            slide = np.eye(4)
            if joint.kind == "prismatic":
                slide[:3, 3] = joint.axis * joint.upper
            child = pose @ joint.origin @ slide
            found.append((joint.child, child))
            todo.append((joint.child, child))
    return found


@lru_cache(maxsize=4)
def urdf_joints(path: Path = DOJO.urdf) -> dict[str, JointSpec]:
    """The URDF's joints, looked up by the name of the link each one moves."""
    specs = map(_joint_spec, ET.parse(path).getroot().findall("joint"))
    return {spec.child: spec for spec in specs}


def _arm_joints(tip: str, path: Path) -> list[JointSpec]:
    """Climbs from ``tip`` through turning joints and returns those six, base first; RuntimeError for any other count."""
    table, link, found = urdf_joints(path), tip, []
    while link in table and table[link].turning:
        found.insert(0, table[link])
        link = table[link].parent
    if len(found) != 6:
        raise RuntimeError(f"{path.name}: {len(found)} revolute joints lead up to {tip}, but the arm needs 6")
    return found


_LAST_ROW = (0.0, 0.0, 0.0, 1.0)


def _joint_turn(axis: np.ndarray, angle: float) -> np.ndarray:
    """Homogeneous matrix turning by ``angle`` radians about the unit vector ``axis``, written out entry by entry."""
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = axis.tolist()
    rest = 1.0 - c
    sx, sy, sz = x * s, y * s, z * s
    # each off-diagonal pair shares one product: (y * x) * rest is (x * y) * rest exactly
    xy, xz, yz = x * y * rest, x * z * rest, y * z * rest
    return np.array(((c + x * x * rest, xy - sz, xz + sy, 0.0),
                     (xy + sz, c + y * y * rest, yz - sx, 0.0),
                     (xz - sy, yz + sx, c + z * z * rest, 0.0),
                     _LAST_ROW))


def advance(pose: np.ndarray, distance: float) -> np.ndarray:
    """A copy of ``pose`` shifted ``distance`` along the pose's own x direction (also for a stack of poses, ``(..., 4, 4)``)."""
    step = distance * pose[..., :3, 0]
    moved = pose.copy()
    np.add(moved[..., :3, 3], step, out=moved[..., :3, 3])
    return moved


def _next_link(pose: np.ndarray, step) -> np.ndarray:
    """The frame after ``pose`` for one (joint, angle) step: times the joint's origin, then times its turn (in that order)."""
    joint, angle = step
    return pose @ joint.origin @ _joint_turn(joint.axis, float(angle))


class ArmModel:
    """One arm: where it stands and its chain to the wrist."""

    def __init__(self, name: str, base: np.ndarray, joints: list[JointSpec], rig: Workcell = DOJO):
        vars(self).update(name=name, base=base, joints=joints, rig=rig)
        self.low, self.high = (np.array(side, float) for side in zip(*rig.joint_ranges))

    @classmethod
    def of(cls, name: str, rig: Workcell = DOJO) -> "ArmModel":
        chain = _arm_joints(rig.tips[name], rig.urdf)
        base = _mount(rig, name)
        return cls(name, base, chain, rig)

    def link_frames(self, q) -> list[np.ndarray]:
        """Poses in the world of the six moving links, link1 first, at joint angles ``q``."""
        frames = list(accumulate(zip(self.joints, q), _next_link, initial=self.base))
        del frames[0]
        return frames

    def wrist(self, q) -> np.ndarray:
        frames = self.link_frames(q)
        if frames:
            return frames.pop()
        raise IndexError("list index out of range")  # no joint angles: as indexing the empty list of frames

    def _reach(self, distance):
        return self.rig.grasp_reach if distance is None else distance

    def grasp_frame(self, q, distance: float | None = None) -> np.ndarray:
        reach = self._reach(distance)
        frames = self.link_frames(q)
        wrist = frames[-1]
        return advance(wrist, reach)

    def _bodies(self) -> list[tuple[int, np.ndarray, Inertial]]:
        """(index of the link frame it rides on, that frame -> centre-of-mass frame, inertial) of every moving body."""
        cached = self.__dict__.get("_body_list")
        if cached is None:
            inertials = urdf_inertials(self.rig.urdf)
            cached = [(k, inertials[j.child].origin, inertials[j.child]) for k, j in enumerate(self.joints) if j.child in inertials]
            last = len(self.joints) - 1
            cached += [(last, pose @ inertials[link].origin, inertials[link])
                       for link, pose in _carried(self.joints[-1].child, self.rig.urdf) if link in inertials]
            self.__dict__["_body_list"] = cached
        return cached

    def inertia_diagonal(self, q) -> np.ndarray:
        """D  The diagonal of the joint-space mass matrix M(q) from the URDF inertials (no armature): for joint j, every body
        beyond it, m |a_j x (c - p_j)|^2 + a_j^T R I R^T a_j (a_j its axis, p_j a point on it, c the body's centre of mass)."""
        frames = self.link_frames(q)
        out = np.zeros(len(self.joints))
        for j, (joint, frame) in enumerate(zip(self.joints, frames)):
            axis, at = frame[:3, :3] @ joint.axis, frame[:3, 3]
            for k, offset, body in self._bodies():
                if k < j:
                    continue
                centre = frames[k] @ offset
                arm = np.cross(axis, centre[:3, 3] - at)
                turn = centre[:3, :3].T @ axis
                out[j] += body.mass * float(arm @ arm) + float(turn @ body.tensor @ turn)
        return out

    def jacobian(self, q, distance: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Linear rows above, angular rows below: how the point ``distance`` ahead of the wrist moves per joint; also its pose."""
        frames = self.link_frames(q)
        point = advance(frames[-1], self._reach(distance))
        columns = [_column(frame, joint.axis, point[:3, 3]) for joint, frame in zip(self.joints, frames)]
        out = np.zeros((6, 6))
        out[:, :len(columns)] = np.transpose(columns)
        return out, point

    def clamp(self, q) -> np.ndarray:
        low, high = self.low, self.high
        return np.asarray(q, dtype=float).clip(low, high)

    def allowed(self, q, slack: float = 1e-6) -> bool:
        q, low, high = np.asarray(q, float), self.low - slack, self.high + slack
        return bool(((q >= low) & (q <= high)).all())


def _column(frame: np.ndarray, axis: np.ndarray, point: np.ndarray) -> tuple:
    """One Jacobian column for the joint turning ``frame`` about its own ``axis``: the velocity of ``point`` (the cross product
    written out), then the world axis."""
    turned = frame[:3, :3] @ axis
    (a, b, c), (x, y, z) = turned.tolist(), (point - frame[:3, 3]).tolist()
    return (b * z - c * y, c * x - a * z, a * y - b * x, a, b, c)


#: ArmModel.of, cached (name, workcell) -> ArmModel
arm_model = lru_cache(maxsize=8)(ArmModel.of)


def centre_line(model: ArmModel, q, spacing: float = 0.02) -> np.ndarray:
    """Samples along the arm from joint 1 out to the fingertips, about ``spacing`` apart or closer; count and order never vary."""
    frames = model.link_frames(q)
    stops = [f[:3, 3] for f in frames] + [advance(frames[-1], model.rig.tip_reach)[:3, 3]]
    points = [stops[0]]
    for k in range(1, len(stops)):
        points.extend(_segment(stops[k - 1], stops[k], spacing))
    return np.array(points)


def _segment(start: np.ndarray, end: np.ndarray, spacing: float):
    """Evenly spaced points after ``start`` up to and including ``end``, at most about ``spacing`` apart (at least one)."""
    step = end - start
    pieces = max(1, math.ceil(float(np.linalg.norm(step)) / spacing))
    return (start + step * (k / pieces) for k in range(1, pieces + 1))


def _mount(rig: Workcell, name: str) -> np.ndarray:
    """Where ``rig`` mounts the named arm: its base pose as a 4x4 matrix."""
    position, heading = rig.bases[name]
    return make_pose(axis_rotation(2, heading), position)


def line_gap(points_a: np.ndarray, points_b: np.ndarray) -> float:
    """Smallest distance (m) from any point of one centre line to any of the other; 6-8 cm already means contact."""
    spread = np.expand_dims(points_a, 1) - points_b[np.newaxis]
    closest = np.linalg.norm(spread, axis=-1).min()
    return float(closest)
