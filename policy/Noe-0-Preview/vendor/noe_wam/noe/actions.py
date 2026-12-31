"""Pure source-to-canonical transforms; no dataset IO or normalization.

Provenance:
    Internal source: archived NOE extraction (F056).
    Source SHA256: c252d11e134ea6f0723a56a4dc0b32b6d79c25ef997c3702d1f22932dc65b425.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F056 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from typing import Literal

import numpy as np

EEF_DIM = 16
JOINTS_PER_ARM = 7
HYBRID_DIM = EEF_DIM + 2 * JOINTS_PER_ARM
XYZ_CHANNELS = (0, 1, 2, 8, 9, 10)
QUATERNION_CHANNELS = (3, 4, 5, 6, 11, 12, 13, 14)
ActionLayout = Literal["eef16", "hybrid30"]
ACTION_LAYOUTS = ("eef16", "hybrid30")
PoseFrame = Literal[
    "relative_eef", "chunk_relative_xyz", "absolute_source", "absolute_head0"
]


def action_dim_for_layout(layout: str) -> int:
    """Retain the source ``action_dim_for_layout`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::action_dim_for_layout; see module provenance
        (F056).
    """
    if layout == "eef16":
        return EEF_DIM
    if layout == "hybrid30":
        return HYBRID_DIM
    raise ValueError(f"Unsupported action layout: {layout!r}")


def layout_for_hybrid(hybrid: bool) -> ActionLayout:
    """Retain the source ``layout_for_hybrid`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::layout_for_hybrid; see module provenance (F056).
    """
    if type(hybrid) is not bool:
        raise ValueError("hybrid must be a boolean")
    return "hybrid30" if hybrid else "eef16"


def hybrid_for_layout(layout: str) -> bool:
    """Retain the source ``hybrid_for_layout`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::hybrid_for_layout; see module provenance (F056).
    """
    action_dim_for_layout(layout)
    return layout == "hybrid30"


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Retain the source ``_qmul`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_qmul; see module provenance (F056).
    """
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return np.concatenate(
        (
            aw * bw - np.sum(av * bv, axis=-1, keepdims=True),
            aw * bv + bw * av + np.cross(av, bv),
        ),
        axis=-1,
    )


def _unit(q: np.ndarray) -> np.ndarray:
    """Retain the source ``_unit`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_unit; see module provenance (F056).
    """
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def continuous_quaternions(q: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Choose deterministic signs within each valid temporal run of each arm.

    The first valid pose uses a positive largest-magnitude component (first
    component wins ties). Subsequent poses choose nonnegative adjacent dot.
    Invalid poses break the run. This is window-local, not an episode-global
    chart on SO(3); q and -q still describe exactly the same rotation.

    Provenance:
        Extracted from archived NOE source::continuous_quaternions; see module provenance
        (F056).
    """
    q, valid = np.asarray(q), np.asarray(valid)
    if (
        q.ndim != 3
        or q.shape[1:] != (2, 4)
        or valid.shape != q.shape[:2]
        or valid.dtype != np.bool_
    ):
        raise ValueError("Expected [T,2,4] quaternions and [T,2] boolean validity")
    if not len(q):
        return q.copy()
    dot = np.sum(q[1:] * q[:-1], axis=-1)
    connected = valid[1:] & valid[:-1] & (dot != 0)
    edges = np.zeros_like(valid)
    edges[1:] = connected & (dot < 0)
    parity = np.logical_xor.accumulate(edges, axis=0)
    # Invalid gaps and exact 180-degree ties begin independently anchored runs.
    starts = np.ones_like(valid)
    starts[1:] = ~connected
    indices = np.broadcast_to(np.arange(len(q))[:, None], valid.shape)
    run_start = np.maximum.accumulate(np.where(starts, indices, 0), axis=0)
    pivot = np.take_along_axis(q, np.abs(q).argmax(axis=-1)[..., None], axis=-1)[..., 0]
    flip = (
        parity
        ^ np.take_along_axis(parity, run_start, axis=0)
        ^ np.take_along_axis(pivot < 0, run_start, axis=0)
    ) & valid
    return np.where(flip[..., None], -q, q)


def transform_eef(
    eef: np.ndarray,
    valid: np.ndarray,
    *,
    frame: PoseFrame,
    anchor: np.ndarray | None = None,
    anchor_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform [T,2,8] in meters/wxyz; each arm's gripper is frame independent.

    Head0 uses one common `T_source_head0` pose for all targets and both
    arms. Relative EEF uses an independent observed TCP pose for each arm.
    Pose inputs must already use consistent source axes, units and TCPs.
    A valid rigid transform does not establish cross-source TCP calibration.

    Provenance:
        Extracted from archived NOE source::transform_eef; see module provenance (F056).
    """
    eef = np.asarray(eef, dtype=np.float64)
    valid = np.asarray(valid)
    if (
        eef.ndim != 3
        or eef.shape[1:] != (2, 8)
        or valid.shape != eef.shape
        or valid.dtype != np.bool_
    ):
        raise ValueError("Expected [T,2,8] EEF values and boolean validity")
    if frame not in (
        "relative_eef",
        "chunk_relative_xyz",
        "absolute_source",
        "absolute_head0",
    ):
        raise ValueError(f"Unsupported pose frame: {frame!r}")

    finite = np.isfinite(eef)
    xyz_ok = (valid & finite)[..., :3].all(axis=-1)
    q_norm = np.linalg.norm(eef[..., 3:7], axis=-1)
    quat_ok = (valid & finite)[..., 3:7].all(axis=-1) & (q_norm > 0.9) & (q_norm < 1.1)
    xyz = np.where(xyz_ok[..., None], eef[..., :3], 0.0)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    quat = _unit(np.where(quat_ok[..., None], eef[..., 3:7], identity))

    if frame == "absolute_source":
        if anchor is not None or anchor_valid is not None:
            raise ValueError("Source-absolute poses do not use an anchor")
    elif frame == "chunk_relative_xyz":
        if anchor is None or anchor_valid is None:
            raise ValueError("Chunk-relative XYZ requires the observed TCP positions")
        anchor, anchor_valid = _xyz_anchor(anchor, anchor_valid)
        xyz -= anchor
        xyz_ok &= anchor_valid
    else:
        if anchor is None or anchor_valid is None:
            raise ValueError(
                "Anchored poses require a source-frame anchor and its validity"
            )
        anchor = np.asarray(anchor, dtype=np.float64)
        anchor_valid = np.asarray(anchor_valid)
        expected = (7,) if frame == "absolute_head0" else (2, 7)
        if (
            anchor.shape != expected
            or anchor_valid.shape != expected[:-1]
            or anchor_valid.dtype != np.bool_
        ):
            raise ValueError(
                f"Expected anchor {expected} and boolean validity {expected[:-1]}"
            )
        norm = np.linalg.norm(anchor[..., 3:], axis=-1)
        ok = (
            anchor_valid
            & np.isfinite(anchor).all(axis=-1)
            & (norm > 0.9)
            & (norm < 1.1)
        )
        if frame == "absolute_head0" and not bool(ok):
            raise ValueError("Missing or invalid calibrated source-to-head0 reference")
        center = np.where(ok[..., None], anchor[..., :3], 0.0)
        q0 = _unit(np.where(ok[..., None], anchor[..., 3:], identity))
        inv = q0 * np.array([1, -1, -1, -1])
        displacement = np.concatenate(
            (np.zeros_like(xyz[..., :1]), xyz - center), axis=-1
        )
        xyz = _qmul(_qmul(inv, displacement), q0)[..., 1:]
        quat = _qmul(inv, quat)
        xyz_ok &= ok
        quat_ok &= ok

    quat = continuous_quaternions(quat, quat_ok)
    grip_ok = valid[..., 7:] & finite[..., 7:]
    output = np.concatenate((xyz, quat, eef[..., 7:]), axis=-1)
    mask = np.concatenate(
        (
            np.broadcast_to(xyz_ok[..., None], xyz.shape),
            np.broadcast_to(quat_ok[..., None], quat.shape),
            grip_ok,
        ),
        axis=-1,
    )
    return np.where(mask, output, 0).astype(np.float32), mask


def _xyz_anchor(anchor, valid):
    """Retain the source ``_xyz_anchor`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_xyz_anchor; see module provenance (F056).
    """
    anchor, valid = np.asarray(anchor), np.asarray(valid)
    if anchor.shape != (2, 3) or valid.shape != (2,) or valid.dtype != np.bool_:
        raise ValueError("Expected two XYZ anchors and one boolean per arm")
    valid = valid & np.isfinite(anchor).all(axis=-1)
    return np.where(valid[:, None], anchor, 0), valid


def restore_chunk_xyz(displacement, valid, *, anchor, anchor_valid):
    """Decode de-normalized [T,2,3] displacements using observed TCP XYZ.

    Provenance:
        Extracted from archived NOE source::restore_chunk_xyz; see module provenance (F056).
    """
    displacement, valid = np.asarray(displacement), np.asarray(valid)
    if (
        displacement.ndim != 3
        or displacement.shape[1:] != (2, 3)
        or valid.shape != displacement.shape
        or valid.dtype != np.bool_
    ):
        raise ValueError("Expected [T,2,3] XYZ values and boolean validity")
    anchor, anchor_valid = _xyz_anchor(anchor, anchor_valid)
    valid = valid.all(axis=-1) & np.isfinite(displacement).all(axis=-1) & anchor_valid
    mask = np.broadcast_to(valid[..., None], displacement.shape)
    return np.where(mask, displacement + anchor, 0), mask


def pack_canonical(
    eef: np.ndarray,
    eef_valid: np.ndarray,
    *,
    include_joints: bool = False,
    joints: np.ndarray | None = None,
    joints_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """EEF16, or EEF16 + two ordered 7-slot absolute-position joint banks.

    Provenance:
        Extracted from archived NOE source::pack_canonical; see module provenance (F056).
    """
    eef, eef_valid = np.asarray(eef), np.asarray(eef_valid)
    if (
        eef.ndim != 3
        or eef.shape[1:] != (2, 8)
        or eef_valid.shape != eef.shape
        or eef_valid.dtype != np.bool_
    ):
        raise ValueError("Expected [T,2,8] EEF values and boolean validity")
    values, masks = eef.reshape(-1, EEF_DIM), eef_valid.reshape(-1, EEF_DIM)
    if not include_joints:
        if joints is not None or joints_valid is not None:
            raise ValueError("Joint data cannot be supplied to EEF16")
    else:
        if (joints is None) != (joints_valid is None):
            raise ValueError("Joint values and validity must be supplied together")
        shape = (len(eef), 2, JOINTS_PER_ARM)
        if joints is None:
            joints, joints_valid = (
                np.zeros(shape, dtype=np.float32),
                np.zeros(shape, dtype=bool),
            )
        else:
            joints, joints_valid = np.asarray(joints), np.asarray(joints_valid)
            if (
                joints.shape != shape
                or joints_valid.shape != shape
                or joints_valid.dtype != np.bool_
            ):
                raise ValueError(
                    "Map joint channels explicitly to [T,2,7]; no truncation"
                )
        values = np.concatenate(
            (values, joints.reshape(-1, 2 * JOINTS_PER_ARM)), axis=-1
        )
        masks = np.concatenate(
            (masks, joints_valid.reshape(-1, 2 * JOINTS_PER_ARM)), axis=-1
        )
    masks = masks & np.isfinite(values)
    return np.where(masks, values, 0).astype(np.float32), masks
