"""Pure-XML URDF parser building serial kinematic chains and collision capsules."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from tvwla.math_utils.lie import make_se3, rpy_to_rot


@dataclass(frozen=True)
class LinkCapsule:
    """Collision capsule expressed in its owning link frame."""

    link_name: str
    p0_local: np.ndarray  # (3,)
    p1_local: np.ndarray  # (3,)
    radius: float


@dataclass(frozen=True)
class URDFJoint:
    name: str
    joint_type: str  # revolute | continuous | prismatic | fixed
    parent: str
    child: str
    origin_T: np.ndarray  # (4, 4) transform from parent link to joint frame
    axis: np.ndarray  # (3,) unit axis in joint frame
    lower: float
    upper: float
    velocity_limit: float
    effort_limit: float


@dataclass(frozen=True)
class KinematicChain:
    robot_name: str
    base_link: str
    tcp_link: str
    joints: List[URDFJoint]  # All joints along base -> tcp (including fixed)
    actuated_indices: List[int]  # Indices into `joints` that are actuated
    link_capsules: Dict[str, LinkCapsule]

    @property
    def dof(self) -> int:
        return len(self.actuated_indices)


def _parse_vec(text: Optional[str], default: Tuple[float, float, float]) -> np.ndarray:
    if not text:
        return np.array(default, dtype=np.float64)
    vals = [float(x) for x in text.strip().split()]
    return np.array(vals[:3], dtype=np.float64)


def _parse_origin(elem: Optional[ET.Element]) -> np.ndarray:
    if elem is None:
        return np.eye(4, dtype=np.float64)
    xyz = _parse_vec(elem.attrib.get("xyz"), (0.0, 0.0, 0.0))
    rpy = _parse_vec(elem.attrib.get("rpy"), (0.0, 0.0, 0.0))
    return make_se3(rpy_to_rot(rpy[0], rpy[1], rpy[2]), xyz)


def _parse_link_capsule(link_elem: ET.Element) -> Optional[LinkCapsule]:
    name = link_elem.attrib["name"]
    coll = link_elem.find("collision")
    if coll is None:
        return None
    T_orig = _parse_origin(coll.find("origin"))
    geom = coll.find("geometry")
    if geom is None:
        return None
    cyl = geom.find("cylinder")
    if cyl is not None:
        radius = float(cyl.attrib.get("radius", 0.03))
        half_len = 0.5 * float(cyl.attrib.get("length", 0.06))
        p0 = T_orig[:3, :3] @ np.array([0.0, 0.0, -half_len]) + T_orig[:3, 3]
        p1 = T_orig[:3, :3] @ np.array([0.0, 0.0, half_len]) + T_orig[:3, 3]
        return LinkCapsule(link_name=name, p0_local=p0, p1_local=p1, radius=radius)
    sph = geom.find("sphere")
    if sph is not None:
        radius = float(sph.attrib.get("radius", 0.02))
        c = T_orig[:3, 3].copy()
        return LinkCapsule(link_name=name, p0_local=c, p1_local=c, radius=radius)
    box = geom.find("box")
    if box is not None:
        size = _parse_vec(box.attrib.get("size"), (0.04, 0.04, 0.04))
        radius = 0.5 * float(np.min(size))
        major_idx = int(np.argmax(size))
        half_ext = np.zeros(3, dtype=np.float64)
        half_ext[major_idx] = max(0.0, 0.5 * float(size[major_idx]) - radius)
        p0 = T_orig[:3, :3] @ (-half_ext) + T_orig[:3, 3]
        p1 = T_orig[:3, :3] @ half_ext + T_orig[:3, 3]
        return LinkCapsule(link_name=name, p0_local=p0, p1_local=p1, radius=radius)
    return None


def parse_urdf_chain(urdf_path: str | Path, tcp_link: str) -> KinematicChain:
    """Parse URDF XML and extract the serial chain from root link to `tcp_link`."""
    tree = ET.parse(Path(urdf_path))
    root = tree.getroot()
    robot_name = root.attrib.get("name", Path(urdf_path).stem)

    capsules: Dict[str, LinkCapsule] = {}
    all_links = set()
    for link_elem in root.findall("link"):
        lname = link_elem.attrib["name"]
        all_links.add(lname)
        cap = _parse_link_capsule(link_elem)
        if cap is not None:
            capsules[lname] = cap

    child_to_joint: Dict[str, URDFJoint] = {}
    children = set()
    for j_elem in root.findall("joint"):
        jname = j_elem.attrib["name"]
        jtype = j_elem.attrib.get("type", "fixed")
        parent = j_elem.find("parent").attrib["link"]  # type: ignore[union-attr]
        child = j_elem.find("child").attrib["link"]  # type: ignore[union-attr]
        origin_T = _parse_origin(j_elem.find("origin"))
        axis_elem = j_elem.find("axis")
        axis_raw = _parse_vec(axis_elem.attrib.get("xyz") if axis_elem is not None else None, (0.0, 0.0, 1.0))
        axis_norm = float(np.linalg.norm(axis_raw))
        axis = axis_raw / axis_norm if axis_norm > 1e-8 else np.array([0.0, 0.0, 1.0])

        limit_elem = j_elem.find("limit")
        lower = float(limit_elem.attrib.get("lower", -3.14159)) if limit_elem is not None else -3.14159
        upper = float(limit_elem.attrib.get("upper", 3.14159)) if limit_elem is not None else 3.14159
        vel = float(limit_elem.attrib.get("velocity", 2.5)) if limit_elem is not None else 2.5
        eff = float(limit_elem.attrib.get("effort", 50.0)) if limit_elem is not None else 50.0

        joint = URDFJoint(
            name=jname,
            joint_type=jtype,
            parent=parent,
            child=child,
            origin_T=origin_T,
            axis=axis,
            lower=lower,
            upper=upper,
            velocity_limit=vel,
            effort_limit=eff,
        )
        child_to_joint[child] = joint
        children.add(child)

    if tcp_link not in all_links:
        raise ValueError(f"TCP link '{tcp_link}' not found in URDF '{urdf_path}'.")

    # Walk backward from tcp_link to root base_link
    chain_rev: List[URDFJoint] = []
    cur = tcp_link
    while cur in child_to_joint:
        j = child_to_joint[cur]
        chain_rev.append(j)
        cur = j.parent
    joints = list(reversed(chain_rev))
    base_link = cur
    actuated = [i for i, j in enumerate(joints) if j.joint_type in ("revolute", "continuous", "prismatic")]

    return KinematicChain(
        robot_name=robot_name,
        base_link=base_link,
        tcp_link=tcp_link,
        joints=joints,
        actuated_indices=actuated,
        link_capsules=capsules,
    )
