"""Every joint set that puts an X5 arm's hand at a pose, in closed form.

X5A.urdf: joints 2, 3 and 4 turn about parallel axes and joint 6's axis crosses joint 5's.  The crossing point W is fixed in the
hand, so the pose gives it; its offset from the plane the parallel joints move in gives joint 1 (two ways); joint 5's axis is at
right angles to joint 6's and to the parallel axes (two ways); what is left is a two-link arm in that plane (two ways).  At most
eight joint sets, BRANCHES, always in the same order: along a path on which the arm meets no singularity, entry k stays one
continuous solution.  Nothing is sampled and nothing is iterated.
"""

from __future__ import annotations

import math

import numpy as np

from .kinematics import ArmModel

#: closed-form joint sets per pose: joint 1, joint 5 and the elbow two ways each (the X5A.urdf joint axes above)
BRANCHES = 8
_TURN = 2.0 * math.pi


def wrapped(angles):
    """Within -pi .. pi."""
    return (np.asarray(angles) + math.pi) % _TURN - math.pi


def cross(a, b) -> np.ndarray:
    """np.cross of (..., 3) arrays, without its overhead."""
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1)


def exact_joints(model: ArmModel, targets, distance: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(joint sets (n, BRANCHES, 6), whether each reaches (n, BRANCHES)) for the poses ``targets`` (n, 4, 4) of the point
    ``distance`` along the wrist (default: the grasp point).  Angles are within a turn, not within the joint ranges.  Where a
    branch does not reach, its joints are those with the elbow straight (or folded) towards the pose."""
    targets = np.asarray(targets, float)
    base = np.linalg.inv(model.base)
    rot = base[:3, :3] @ targets[:, :3, :3]
    ahead = rot[:, :, 0]
    at = targets[:, :3, 3] @ base[:3, :3].T + base[:3, 3] - model._reach(distance) * ahead
    first, second, third, fourth, fifth, sixth = (joint.origin[:3, 3] for joint in model.joints)
    centre = at - sixth[0] * ahead  # where the axes of joints 5 and 6 cross
    side, radius = fifth[1], np.hypot(centre[:, 0], centre[:, 1])
    heading = np.arctan2(centre[:, 1], centre[:, 0])
    lean = np.arcsin(np.clip(side / np.maximum(radius, 1e-12), -1.0, 1.0))
    joints, reaches = np.empty((len(targets), BRANCHES, 6)), np.empty((len(targets), BRANCHES), bool)
    upper, fore = third[0], math.hypot(fourth[0], fourth[2])
    bend = math.atan2(-fourth[2], fourth[0])
    for shoulder in range(2):
        q1 = heading + lean if shoulder == 0 else heading + math.pi - lean
        c1, s1 = np.cos(q1), np.sin(q1)
        out, across, up = np.stack([c1, s1, 0 * c1], 1), np.stack([-s1, c1, 0 * c1], 1), np.array([0.0, 0.0, 1.0])
        normal = cross(across, ahead)
        size = np.linalg.norm(normal, axis=1)
        normal = np.where(size[:, None] > 1e-9, normal / np.maximum(size, 1e-12)[:, None], up)  # ahead along the axes: any will do
        for wrist in range(2):
            axis = normal if wrist == 0 else -normal  # joint 5's
            y4 = -across
            x4 = cross(y4, axis)
            q5 = np.arctan2(np.sum(ahead * y4, 1), np.sum(ahead * x4, 1))
            tilt = np.arctan2(-x4[:, 2], np.sum(x4 * out, 1))  # joint 2 - joint 3 - joint 4
            elbow_end = centre - fifth[0] * x4 - side * y4
            vx = np.sum(elbow_end * out, 1) - second[0]
            vz = elbow_end[:, 2] - first[2] - second[2]
            share = (vx * vx + vz * vz - upper * upper - fore * fore) / (2.0 * upper * fore)
            opening = np.arccos(np.clip(share, -1.0, 1.0))
            for elbow in range(2):
                k = 4 * shoulder + 2 * wrist + elbow
                q3 = (opening if elbow == 0 else -opening) - bend
                ux = upper + np.cos(q3) * fore * math.cos(bend) - np.sin(q3) * fore * math.sin(bend)
                uz = np.sin(q3) * fore * math.cos(bend) + np.cos(q3) * fore * math.sin(bend)
                q2 = np.arctan2(uz, ux) - np.arctan2(vz, vx)
                q = np.stack([q1, q2, q3, q2 - q3 - tilt, q5, np.zeros(len(q1))], 1)
                joints[:, k] = q
                # joint 6: what turn about its axis is left
                z5 = -axis  # joint 5's frame is the hand's at joint 6 = 0, turned half a turn about x (joint 6's origin)
                y5 = cross(z5, ahead)
                joints[:, k, 5] = np.arctan2(np.sum(rot[:, :, 1] * z5, 1), np.sum(rot[:, :, 1] * y5, 1))
                reaches[:, k] = (np.abs(share) <= 1.0) & (radius >= abs(side))
    return wrapped(joints), reaches
