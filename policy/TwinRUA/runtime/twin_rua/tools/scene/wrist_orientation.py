"""Compute wrist-camera orientation relative to canonical head view from end-effector or optical pose."""

from __future__ import annotations

from io import BytesIO
import math

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from twin_rua.services.environment.contracts import RequestRejected
from twin_rua.tools.toolkit import ImageAttachment

_S3_2 = float(np.sqrt(3.0) / 2.0)

# Rigid X5 wrist hand-eye mount R_tcp^T @ R_optical:
#   optical +X (image right) = -Y_tcp (-closing_axis)
#   optical +Y (image down)  = -0.5 * X_tcp - (sqrt(3)/2) * Z_tcp
#   optical +Z (forward)     = +(sqrt(3)/2) * X_tcp - 0.5 * Z_tcp
R_X5_TCP_FROM_OPTICAL = np.array(
    [
        [0.0, -0.5, _S3_2],
        [-1.0, 0.0, 0.0],
        [0.0, -_S3_2, -0.5],
    ],
    dtype=float,
)


def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _valid_rot3(mat) -> np.ndarray | None:
    try:
        arr = np.asarray(mat, dtype=float)
        if arr.shape == (4, 4):
            arr = arr[:3, :3]
        if arr.shape != (3, 3) or not np.isfinite(arr).all():
            return None
        if not np.allclose(arr.T @ arr, np.eye(3), atol=2e-2) or np.linalg.det(arr) <= 0.5:
            return None
        return arr
    except (TypeError, ValueError):
        return None


def _tcp_rotation_from_arm(arm_obj) -> np.ndarray | None:
    pose = _get(arm_obj, "control_pose")
    if pose is None:
        return None
    quat = _get(pose, "quaternion")
    if quat is None or len(quat) != 4:
        return None
    try:
        q = np.asarray(quat, dtype=float)
        if not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
            return None
        return Rotation.from_quat(q, scalar_first=True).as_matrix()
    except (TypeError, ValueError):
        return None


def head_reference_axes(manifest: dict | None = None, state=None) -> dict:
    """Resolve canonical upright axes anchored to the fixed head camera (or robot root forward fallback)."""
    cams = (manifest or {}).get("cameras") or {}
    for hname in ("head", "press_bottom_head"):
        hcam = cams.get(hname)
        R_h = _valid_rot3((hcam or {}).get("T_world_from_optical")) if isinstance(hcam, dict) else None
        if R_h is not None:
            u_h = -R_h[:, 1]
            r_h = R_h[:, 0]
            u_xy = np.array([u_h[0], u_h[1], 0.0], dtype=float)
            n_xy = float(np.linalg.norm(u_xy))
            if n_xy >= 1e-3:
                u_table = u_xy / n_xy
            else:
                r_xy = np.array([r_h[0], r_h[1], 0.0], dtype=float)
                rn = float(np.linalg.norm(r_xy))
                u_table = np.array([-r_xy[1], r_xy[0], 0.0], dtype=float) / rn if rn >= 1e-3 else np.array([0.0, 1.0, 0.0])
            return dict(u_table=u_table, world_up=np.array([0.0, 0.0, 1.0]), u_head_3d=u_h / float(np.linalg.norm(u_h)), source="head_optical")

    st = state if state is not None else (manifest or {}).get("state")
    arms = _get(st, "arms") or {}
    fwd_vecs = []
    up_vecs = []
    for arm_obj in arms.values():
        meta = _get(arm_obj, "metadata") or {}
        raw_root = _get(arm_obj, "T_world_from_root")
        if raw_root is None:
            raw_root = _get(meta, "T_world_from_root")
        R_root = _valid_rot3(raw_root)
        if R_root is not None:
            fwd_vecs.append(R_root[:, 0])
            up_vecs.append(R_root[:, 2])
    if fwd_vecs:
        fwd = np.mean(fwd_vecs, axis=0)
        w_up = np.mean(up_vecs, axis=0)
        wn = float(np.linalg.norm(w_up))
        world_up = w_up / wn if wn >= 1e-3 else np.array([0.0, 0.0, 1.0])
        u_xy = fwd - float(fwd @ world_up) * world_up
        un = float(np.linalg.norm(u_xy))
        u_table = u_xy / un if un >= 1e-3 else np.array([0.0, 1.0, 0.0])
        u_h = _S3_2 * u_table + 0.5 * world_up
        return dict(u_table=u_table, world_up=world_up, u_head_3d=u_h / float(np.linalg.norm(u_h)), source="robot_root_forward")

    u_table = np.array([0.0, 1.0, 0.0], dtype=float)
    world_up = np.array([0.0, 0.0, 1.0], dtype=float)
    u_h = np.array([0.0, _S3_2, 0.5], dtype=float)
    return dict(u_table=u_table, world_up=world_up, u_head_3d=u_h, source="world_default")


def _hand_eye_matrix(arm_name: str, manifest: dict | None = None) -> np.ndarray:
    """Measure R_tcp^T @ R_optical strictly from the SAME calibrated snapshot frame; else use X5 mount."""
    if isinstance(manifest, dict):
        cams = manifest.get("cameras") or {}
        snap_state = manifest.get("state")
        arms = _get(snap_state, "arms") or {}
        arm_obj = arms.get(arm_name)
        if arm_obj is not None:
            R_tcp = _tcp_rotation_from_arm(arm_obj)
            if R_tcp is not None:
                for cname in (f"{arm_name}_wrist", f"press_bottom_{arm_name}_wrist"):
                    R_opt = _valid_rot3((cams.get(cname) or {}).get("T_world_from_optical"))
                    if R_opt is not None:
                        return R_tcp.T @ R_opt
    return R_X5_TCP_FROM_OPTICAL


def orientation_from_optical(R_opt: np.ndarray, head_ref: dict, *, basis: str, compact: bool = False) -> dict:
    """Compute wrist-camera orientation relative to canonical head upright direction."""
    r_w = R_opt[:, 0]
    u_w = -R_opt[:, 1]
    f_w = R_opt[:, 2]

    u_table = head_ref["u_table"]
    world_up = head_ref["world_up"]
    u_head_3d = head_ref["u_head_3d"]

    proj_table = float(np.hypot(r_w @ u_table, u_w @ u_table))
    proj_vert = float(np.hypot(r_w @ world_up, u_w @ world_up))
    if float(f_w[2]) < -0.20 and proj_table >= 0.35:
        u_ref = u_table
        ref_plane = "tabletop_xy"
    elif proj_vert >= 0.35:
        u_ref = world_up
        ref_plane = "vertical_z"
    else:
        u_ref = u_head_3d
        ref_plane = "head_3d"

    c_right = float(r_w @ u_ref)
    c_up = float(u_w @ u_ref)
    alpha = float(np.degrees(np.arctan2(c_right, c_up)))
    if alpha <= -180.0 + 1e-6:
        alpha = 180.0
    alpha = round(alpha, 2) or 0.0

    if abs(alpha) <= 45.0:
        quadrant = "upright"
        cw_deg = 0
    elif abs(alpha) > 135.0:
        quadrant = "inverted_180"
        cw_deg = 180
    elif alpha < 0.0:
        # Canonical head-up points left (9 o'clock) in raw wrist image -> rotate 90 deg CW to bring left to top.
        quadrant = "rotated_90_ccw"
        cw_deg = 90
    else:
        # Canonical head-up points right (3 o'clock) in raw wrist image -> rotate 270 deg CW (90 CCW) to bring right to top.
        quadrant = "rotated_90_cw"
        cw_deg = 270

    is_inverted = quadrant == "inverted_180"
    is_rotated = cw_deg != 0
    out = dict(
        head_up_in_wrist_deg=alpha,
        quadrant=quadrant,
        is_inverted_180=is_inverted,
        upright_rotate_cw_deg=cw_deg,
    )
    if not compact:
        out.update(
            is_rotated=is_rotated,
            basis=basis,
            reference_plane=ref_plane,
            reference_source=head_ref["source"],
        )
    if is_inverted:
        out["glyph_warning"] = (
            "Wrist view is inverted ~180 deg relative to canonical head camera: orientation-sensitive markings, "
            "180-deg-ambiguous characters, directional symbols, and horizontal reading order appear inverted in raw wrist RGB. "
            "Anchor upright orientation to head RGB or use wrist_view_orientation / upright_to_head=true."
        )
    elif is_rotated:
        out["glyph_warning"] = (
            f"Wrist view is rotated ({quadrant}, rotate {cw_deg} deg CW for upright) relative to canonical head camera: "
            "anchor orientation-sensitive characters or directional markings to head RGB or use wrist_view_orientation / upright_to_head=true."
        )
    return out


def rotate_rgb_cw(canvas: np.ndarray, cw_deg: int) -> np.ndarray:
    if cw_deg == 90:
        return cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE)
    if cw_deg == 180:
        return cv2.rotate(canvas, cv2.ROTATE_180)
    if cw_deg == 270:
        return cv2.rotate(canvas, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return canvas


def snapshot_wrist_orientations(manifest: dict, camera_names) -> dict[str, dict]:
    """Compute orientation_vs_head for wrist cameras in a snapshot manifest."""
    if not isinstance(manifest, dict):
        return {}
    cams = manifest.get("cameras") or {}
    state = manifest.get("state")
    arms = _get(state, "arms") or {}
    head_ref = head_reference_axes(manifest, state)
    out = {}
    for name in camera_names:
        if name in ("head", "press_bottom_head"):
            continue
        item = cams.get(name) or {}
        R_opt = _valid_rot3(item.get("T_world_from_optical"))
        basis = "calibrated_optical"
        if R_opt is None:
            arm_name = None
            for prefix in ("press_bottom_", ""):
                stripped = name[len(prefix):] if prefix and name.startswith(prefix) else name
                if stripped.endswith("_wrist"):
                    cand = stripped[:-6]
                    if cand in arms:
                        arm_name = cand
                        break
            if arm_name is not None:
                R_tcp = _tcp_rotation_from_arm(arms[arm_name])
                if R_tcp is not None:
                    R_opt = R_tcp @ _hand_eye_matrix(arm_name, manifest)
                    basis = "end_effector_pose"
        if R_opt is not None:
            out[name] = orientation_from_optical(R_opt, head_ref, basis=basis, compact=False)
    return out


def state_wrist_orientations(state) -> dict[str, dict]:
    """Compute compact end-effector-derived wrist_view_vs_head per arm for state_for_model."""
    arms = _get(state, "arms") or {}
    if not arms:
        return {}
    head_ref = head_reference_axes(None, state)
    out = {}
    for arm_name, arm_obj in arms.items():
        meta = _get(arm_obj, "metadata") or {}
        has_root = (_get(arm_obj, "T_world_from_root") is not None) or ("T_world_from_root" in meta)
        if not has_root and arm_name not in ("left", "right"):
            continue
        R_tcp = _tcp_rotation_from_arm(arm_obj)
        if R_tcp is not None:
            out[arm_name] = orientation_from_optical(
                R_tcp @ R_X5_TCP_FROM_OPTICAL, head_ref, basis="end_effector_pose", compact=True
            )
    return out


def camera_orientation_vs_head(manifest: dict, camera_name: str, state=None) -> dict | None:
    """Resolve orientation_vs_head for any named camera in a snapshot (head returns 0 deg upright)."""
    head_ref = head_reference_axes(manifest, state)
    if camera_name in ("head", "press_bottom_head"):
        return dict(
            head_up_in_wrist_deg=0.0,
            quadrant="upright",
            is_inverted_180=False,
            is_rotated=False,
            upright_rotate_cw_deg=0,
            basis="canonical_head",
            reference_plane="head_3d",
            reference_source=head_ref["source"],
        )
    mapped = snapshot_wrist_orientations(manifest, [camera_name])
    return mapped.get(camera_name)


def evaluate_wrist_orientation_tool(
    episode,
    *,
    arm: str | None = None,
    pose=None,
    snapshot_id: str | None = None,
    box_xyxy=None,
    return_upright_image: bool = False,
) -> tuple[dict, list[ImageAttachment]]:
    """Dedicated 0-step tool handler for wrist_view_orientation."""
    want_image = bool(return_upright_image or box_xyxy is not None)
    if pose is not None:
        if arm is None:
            raise RequestRejected("Supply arm when evaluating a candidate pose.")
        if want_image:
            raise RequestRejected("Cannot combine candidate pose preview with image cropping/uprighting; omit pose to upright a captured snapshot.")
        if len(pose) != 6 or any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)) for v in pose):
            raise RequestRejected("pose must be 6 finite numbers [x,y,z,roll,pitch,yaw] in metres and radians.")
        if any(abs(float(a)) > 2.0 * math.pi + 0.1 for a in pose[3:]):
            raise RequestRejected(
                "pose[3:] orientation must be Euler XYZ in RADIANS (within [-2*pi, 2*pi], e.g. 1.5708 for 90 deg; "
                "read control_pose.rpy_xyz_rad), not degrees."
            )

    manifest = None
    if snapshot_id is not None:
        manifest = episode.env.snapshot(snapshot_id)
    elif getattr(episode, "latest_snapshot", None):
        manifest = episode.latest_snapshot

    if want_image and manifest is None:
        raise RequestRejected("Supply snapshot_id (or call capture_scene first) to return an upright wrist image.")

    state = (manifest or {}).get("state") if manifest is not None and (snapshot_id is not None or want_image) else (
        getattr(episode, "state", None) or (manifest or {}).get("state")
    )
    arms_map = _get(state, "arms") or {}
    env_arms = [a.name if hasattr(a, "name") else str(a)
                for a in (getattr(getattr(getattr(episode, "description", None), "environment", None), "arms", None) or ())]
    valid_arms = list(dict.fromkeys([*env_arms, *list(arms_map.keys())]))
    if arm is not None:
        if valid_arms and arm not in valid_arms:
            raise RequestRejected(f"Unknown arm {arm!r}; choose from {valid_arms}.")
        selected_arms = [arm]
    else:
        selected_arms = valid_arms
    if not selected_arms:
        raise RequestRejected("No robot arms available in the current state or snapshot.")

    head_ref = head_reference_axes(manifest, state)
    reports = {}
    images: list[ImageAttachment] = []

    for aname in selected_arms:
        cam_name = f"{aname}_wrist"
        if pose is not None:
            R_tcp = Rotation.from_euler("xyz", [float(v) for v in pose[3:]], degrees=False).as_matrix()
            R_opt = R_tcp @ _hand_eye_matrix(aname, manifest)
            info = orientation_from_optical(R_opt, head_ref, basis="candidate_end_effector_pose", compact=False)
        else:
            R_opt = None
            basis = "end_effector_pose"
            cur_sv = _get(state, "state_version")
            snap_sv = (manifest or {}).get("state_version") if isinstance(manifest, dict) else None
            same_frame_manifest = manifest is not None and (snapshot_id is not None or want_image or cur_sv is None or snap_sv == cur_sv)
            if same_frame_manifest:
                cdict = ((manifest.get("cameras") or {}).get(cam_name) or {})
                R_opt = _valid_rot3(cdict.get("T_world_from_optical"))
                if R_opt is not None:
                    basis = "calibrated_optical"
            if R_opt is None and aname in arms_map:
                R_tcp = _tcp_rotation_from_arm(arms_map[aname])
                if R_tcp is not None:
                    R_opt = R_tcp @ _hand_eye_matrix(aname, manifest)
                    basis = "end_effector_pose"
            if R_opt is None and same_frame_manifest:
                cdict = ((manifest.get("cameras") or {}).get(cam_name) or {})
                R_opt = _valid_rot3(cdict.get("T_world_from_optical"))
                if R_opt is not None:
                    basis = "calibrated_optical"
            if R_opt is None:
                raise RequestRejected(f"Cannot resolve end-effector or optical orientation for arm {aname!r}.")
            info = orientation_from_optical(R_opt, head_ref, basis=basis, compact=False)
            if basis == "calibrated_optical" and aname in arms_map:
                R_tcp = _tcp_rotation_from_arm(arms_map[aname])
                if R_tcp is not None:
                    ee_info = orientation_from_optical(
                        R_tcp @ _hand_eye_matrix(aname, manifest), head_ref, basis="end_effector_pose", compact=True
                    )
                    info["ee_derived_deg"] = ee_info["head_up_in_wrist_deg"]

        report = dict(camera=cam_name, **info)
        if want_image:
            cams = (manifest or {}).get("cameras") or {}
            frame = cams.get(cam_name)
            if frame is None:
                raise RequestRejected(f"Camera {cam_name!r} is absent from snapshot {manifest.get('snapshot_id')!r}.")
            mirror = episode.artifact_mirror
            ref = mirror.mirror_ref(frame["rgb"])
            with Image.open(BytesIO(mirror.store.read_bytes(ref["artifact_id"]))) as im:
                src = im.convert("RGB")
            h, w = frame["image_size"]
            if src.size != (w, h):
                raise RequestRejected("RGB dimensions differ from the snapshot manifest.")
            if box_xyxy is not None:
                x0, y0, x1, y1 = map(int, box_xyxy)
                x1, y1 = x1 - (x1 == w), y1 - (y1 == h)
                if not (0 <= x0 <= x1 < w and 0 <= y0 <= y1 < h):
                    raise RequestRejected(f"Supply an inclusive box_xyxy within 0..{w - 1} by 0..{h - 1}.")
            else:
                x0, y0, x1, y1 = 0, 0, w - 1, h - 1
            cropped = np.asarray(src.crop((x0, y0, x1 + 1, y1 + 1)))
            cw_deg = int(info["upright_rotate_cw_deg"])
            upright = rotate_rgb_cw(cropped, cw_deg)
            ok, enc = cv2.imencode(".png", cv2.cvtColor(upright, cv2.COLOR_RGB2BGR))
            if not ok:
                raise RequestRejected("Failed to encode upright wrist PNG.")
            att_name = f"upright_{cam_name}"
            images.append(ImageAttachment(enc.tobytes(), mime_type="image/png", name=att_name))
            report.update(
                image_camera=att_name,
                source_box_xyxy=[x0, y0, x1, y1],
                rotated_cw_deg_applied=cw_deg,
                upright_size_wh=[int(upright.shape[1]), int(upright.shape[0])],
                pixel_coordinate_note="Rotated image is for canonical upright visual reading (matching head); use unrotated native coordinates for locate/coordinates.",
            )
        reports[aname] = report

    cur_sv = _get(state, "state_version")
    snap_sv = (manifest or {}).get("state_version") if isinstance(manifest, dict) else None
    rep_sid = (manifest or {}).get("snapshot_id") if (snapshot_id is not None or want_image or (manifest is not None and (cur_sv is None or snap_sv == cur_sv))) else None
    payload = dict(
        canonical_reference="head",
        reference_source=head_ref["source"],
        snapshot_id=rep_sid,
        state_version=snap_sv if (snapshot_id is not None or want_image) else cur_sv,
        arms=reports,
    )
    if images:
        payload["image_cameras"] = [im.name for im in images]
    return payload, images
