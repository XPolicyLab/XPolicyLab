"""Zero-history Visual Critic for completion, scene state and thin grasps.

Design invariants:
- Strictly stateless per call: each review constructs a
  brand-new ephemeral ``ModelClient`` with an identity ``ContextManager`` (zero conversation history,
  zero tools, zero cross-call memory) and closes it in ``finally:``.
- Strict mode input separation:
  * ``completion()`` (auto-triggered on every ``finish(status='success')``): receives ONLY the
    official task instruction, current multi-view raw RGB photos, and pure-RGB fixed-camera
    before/after changed-ROI magnified comparison plates. NEVER receives Twin state, Twin overlays,
    or unverified agent completion claims.
  * ``state_audit()`` (agent-callable via ``visual_audit`` when uncertain): receives current
    multi-view raw RGB photos, projected Twin UID wireframe/box overlay plates, magnified
    live focus-UID, changed-region or gripper crops, measured arm state, Twin state and the question.
  * ``thin_grasp_audit()`` compares wrist and fixed-camera RGB across one test displacement.
    Its verdict is advisory and has no authority over Twin attachment.
- Strict General-Agent-Track compliance: zero task names, zero demo videos, zero simulator
  privileged state/scores/rewards/step limits; recursive allowlist scrubbing; fail-open on missing
  credentials, network errors, timeouts, preprocessing errors, or malformed model outputs.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from twin_rua.context import ContextManager
from twin_rua.context.history import create_context_policy
from twin_rua.provider.client import ModelClient

_REAL_MODEL_CLIENT = ModelClient
from twin_rua.provider.registry import build_provider_adapter
from twin_rua.services.twin.features import enabled

_FORBIDDEN_SUBSTRINGS = (
    "reward", "score", "step_lim", "step_limit", "task_success",
    "simulator", "privileged", "demo_video", "oracle", "ground_truth",
)

_MAX_IMAGE_BYTES = 8 * 1024 * 1024
_MAX_IMAGES = 10

_RESPONSES_PROFILE_FALLBACK = {
    "aliyun.gemini_chat_completions": "aliyun.chat_completions",
    "aliyun.messages": "aliyun.chat_completions",
    "passthrough.messages": "passthrough.responses",
}

_OBB_EDGES = (
    (0, 1), (1, 3), (3, 2), (2, 0),
    (4, 5), (5, 7), (7, 6), (6, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)

_COMPLETION_SYSTEM_PROMPT = (
    "You are an independent, strictly skeptical, zero-history RGB visual completion critic for a "
    "bimanual tabletop manipulation robot. You have ZERO prior conversation history and NO tools. "
    "Judge ONLY from the attached official task instruction and raw multi-view RGB photos "
    "(including initial vs live fixed-camera changed-region magnified crops when attached). "
    "Evaluate every visibly checkable terminal physical requirement: object placement, ordering, "
    "containment, seating depth, upright vs tilted/toppled orientation, polarity/facing, unintended "
    "disturbance/drops, and whether arms/grippers returned open if instructed. "
    "Before calling an off-center object tipped over, compare its posture with INITIAL(t=0) in the "
    "same camera view and ROI. Perspective foreshortening alone cannot establish a change in tilt. "
    "Calibration against false rejections: evaluate ONLY physical states visibly verifiable in the "
    "attached photos; do NOT reject solely because past intermediate or transient steps occurred "
    "earlier and are not pictured now, or for harmless small rendering/viewpoint differences. "
    "Inability to observe past or transient multi-step actions in terminal photos must NEVER be "
    "rated 'decisive' or yield verdict='reject'. At most use 'uncertain' for that missing history. "
    "Visible spilled material outside the receiver or shallow or partial fill relative to the source "
    "volume is a 'major' or 'decisive' issue. Never return 'accept' in those cases. "
    "In fix_plan, never suggest cleaning or wiping a spill with a tool or cloth that is absent from the scene. "
    "Do not invent terminal constraints absent from task_instruction, such as placing or releasing a held upright "
    "container when upright orientation is the only stated requirement. If a spill occurred and receiver fill may "
    "be insufficient, direct recovery toward checking or draining remaining source contents instead of wiping or "
    "setting the source down. "
    "Reject whenever any visibly verifiable terminal requirement clearly fails. Use 'uncertain' "
    "when the decisive surface or cavity is hidden/occluded. "
    "Return ONLY valid JSON matching: "
    '{"verdict":"accept"|"reject"|"uncertain","confidence":0.0..1.0,'
    '"issues":[{"kind":"object"|"placement"|"orientation"|"support"|"held"|"occlusion"|"arm_return"|"other",'
    '"severity":"minor"|"major"|"decisive","evidence":"..."}],'
    '"visual_evidence":"2-4 factual sentences citing exact camera observations",'
    '"fix_plan":"concrete geometric recovery action if verdict!=accept, else empty string"}.'
)

_AUDIT_SYSTEM_PROMPT = (
    "You are an independent, zero-history RGB scene and Digital Twin state auditor for a bimanual "
    "tabletop manipulation robot. You have ZERO prior conversation history and NO tools. "
    "Live measured arm positions and gripper_opening_m are authoritative sensor ground truth. "
    "Never describe closed or pinching jaws as open, or open jaws as closed, based on appearance. "
    "Normalized opening runs from 0 (closed) to 1 (open). A gap alone cannot prove possession. "
    "When an arm reports gripper_in_close_deadband=true (with gripper_deadband_max_m ~0.0024 m), "
    "the public gripper reading is clamped at its <=2.4 mm lower deadband: physical pad separation "
    "lies anywhere in [0.8 mm, 2.4 mm], so gripper_opening_m (~0.0008 m) and normalized_opening "
    "(0.0) cannot distinguish empty pad-on-pad contact from pinching a <=2.4 mm thin or compliant "
    "item (such as a thin disc, plate, sheet, or fabric). Under gripper_in_close_deadband=true, never treat "
    "gripper_opening_m or normalized_opening=0 as proof of empty jaws; judge possession from raw "
    "wrist and scene RGB visibility, clearance, and co-motion. "
    "For visual claims inspect the raw multi-view RGB photos FIRST, then compare the "
    "projected Twin UID wireframe/box overlays and Twin state summary against what is visibly "
    "present in raw RGB. Treat coordinates, displacements, object counts, and state claims in the "
    "caller's question as UNVERIFIED HYPOTHESES. Never echo, paraphrase, or confirm them unless "
    "independently supported by raw RGB pixels. A single oblique fixed view (e.g., head alone) "
    "cannot distinguish an elevated or stacked object from one farther behind on the tabletop "
    "along the same viewing ray. If depth remains ambiguous, report support_state='unclear' and "
    "sync='uncertain', and recommend a parallax check from a second vantage before claiming 'on_table'. "
    "In a close oblique wrist view, an object resting beneath open jaws can fill the foreground "
    "between the finger pads. Verify clearance, shadows, and support in wider views before declaring 'in_air'. "
    "Treat Twin labels, boxes, poses, held_by, and support_state as hypotheses "
    "to verify—NOT ground truth. Explicitly report Twin sync lag, drifted or phantom boxes, "
    "identity swaps, wrong support_state (on_table/on_object/dropped/in_air), wrong held_by, "
    "tilted or toppled objects, occlusion, or missing objects. If Twin is unavailable, still answer "
    "from raw RGB and set sync='unavailable'. If a decisive surface is hidden, use 'unclear'/'uncertain'. "
    "Return ONLY valid JSON matching: "
    '{"answer":"direct factual answer to the question","confidence":0.0..1.0,'
    '"sync":"in_sync"|"lagging"|"unavailable"|"uncertain",'
    '"objects":[{"uid":"...","box_match":"matches"|"does_not_match"|"unprojectable"|"unclear",'
    '"physical_state":"upright"|"tilted"|"toppled"|"occluded"|"missing"|"unclear",'
    '"support_state":"on_table"|"on_object"|"dropped"|"in_air"|"unclear",'
    '"held_by":"left"|"right"|null,"evidence":"..."}],'
    '"evidence":"2-4 factual sentences citing exact cameras",'
    '"recommended_check":"optional concise next observation or recovery step, else empty string"}.'
)

_THIN_GRASP_SYSTEM_PROMPT = (
    "You are a skeptical, zero-history RGB co-motion auditor with no tools. Compare BEFORE_LIFT "
    "and AFTER_LIFT for a thin or compliant grasp. The specified arm closed into the <= 2.4 mm "
    "sensor deadband [0.8 mm, 2.4 mm] and moved from before_pose_xyz to after_pose_xyz by "
    "delta_xyz_m during a test lift or displacement. Proprioception cannot distinguish empty "
    "pad-on-pad contact from pinching a <= 2.4 mm rigid item or a compliant cloth fold. "
    "Candidate descriptions are unverified hypotheses. Judge only visible RGB evidence. "
    "In the moving wrist camera the pads stay at fixed pixels. A grasped item or fold stays locked "
    "between them while the tabletop or holder recedes. A missed item shifts with the background. "
    "In the fixed head camera a grasped rigid item rises or translates out of its slot or off its "
    "surface. A compliant garment lifts or tensions at the pinch. An empty grasp leaves the item "
    "undisturbed at its BEFORE_LIFT pixels. Never infer grasped from an item merely below the pads "
    "without co-motion. Never guess empty when the pads or wrist occlude the edge. If neither "
    "co-motion nor stationary retention is clearly visible, return uncertain. Cite only supplied views. "
    "Return ONLY valid JSON matching "
    '{"verdict":"grasped"|"empty"|"uncertain","confidence":0.0..1.0,"co_motion_observed":true|false|null,'
    '"visual_evidence":"2-3 factual sentences comparing BEFORE vs AFTER wrist and head observations",'
    '"recommended_action":"concise next step if empty or uncertain, else empty string"}.'
)


@dataclass(frozen=True)
class CriticResult:
    available: bool
    mode: str
    result: dict[str, Any] | None = None
    error: str | None = None
    latency_s: float = 0.0
    model: str | None = None

    def to_payload(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "mode": self.mode,
            "result": self.result,
            "error": self.error,
            "latency_s": round(float(self.latency_s), 3),
            **({"model": self.model} if self.model else {}),
        }


def visual_critic_enabled() -> bool:
    return enabled("RD_VISUAL_CRITIC", "1")


def _scrub_forbidden(obj: Any) -> Any:
    """Recursively strip any key containing forbidden oracle/scoring terms and non-finite floats."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            kl = str(k).casefold()
            if any(bad in kl for bad in _FORBIDDEN_SUBSTRINGS):
                continue
            cleaned[k] = _scrub_forbidden(v)
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [_scrub_forbidden(item) for item in obj]
    return obj


def _safe_float_list(seq: Any, expected_len: int, *, positive: bool = False, digits: int = 4) -> list[float] | None:
    if not isinstance(seq, (list, tuple, np.ndarray)) or len(seq) != expected_len:
        return None
    out: list[float] = []
    for v in seq:
        if isinstance(v, bool):
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv) or (positive and fv <= 0.0):
            return None
        out.append(round(fv, digits))
    return out


def upright_tilt_deg(quaternion_wxyz: Any) -> float | None:
    """Angle in degrees between object local +Z and world +Z (0=upright, 90=flat on side, 180=inverted)."""
    q_clean = _safe_float_list(quaternion_wxyz, 4, digits=8)
    if q_clean is None:
        return None
    q = np.asarray(q_clean, dtype=float)
    n = float(np.linalg.norm(q))
    if n <= 1e-9:
        return None
    q = q / n
    rot = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    cos_z = float(np.clip(rot[2, 2], -1.0, 1.0))
    return round(math.degrees(math.acos(cos_z)), 2)


_FIXED_CAMERA_EXACT = frozenset({
    "head", "front", "top", "overhead", "scene", "third_person", "side", "left_side", "right_side", "base",
})


def _is_fixed_camera(
    name: str,
    live_cal: dict[str, Any] | None = None,
    init_cal: dict[str, Any] | None = None,
    *,
    require_cal: bool = False,
) -> bool:
    low = str(name or "").strip().casefold()
    if not low:
        return False
    if any(tok in low for tok in ("wrist", "hand", "arm", "gripper", "finger", "ee", "end_effector")):
        return False
    # If calibration maps are supplied, require affirmative proof of immutable 4x4 finite extrinsics (never fall through!).
    if require_cal or live_cal is not None or init_cal is not None:
        if not (isinstance(live_cal, dict) and isinstance(init_cal, dict)):
            return False
        t_live = live_cal.get("T_world_from_optical")
        t_init = init_cal.get("T_world_from_optical")
        if t_live is None or t_init is None:
            return False
        try:
            a = np.asarray(t_live, dtype=float)
            b = np.asarray(t_init, dtype=float)
            if a.shape != (4, 4) or b.shape != (4, 4) or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                return False
            return bool(np.allclose(a, b, atol=1e-3))
        except Exception:
            return False
    return low in _FIXED_CAMERA_EXACT or low.startswith(("head_", "front_", "top_", "overhead_", "scene_"))


def _audit_row_visible(row: dict, focused: bool) -> bool:
    return focused or (row.get("tracking") not in ("lost", "missing") and row.get("pose_valid") is not False)


def snapshot_twin_for_critic(
    twin: Any,
    *,
    live_snapshot_id: str | None = None,
    live_state_version: int | None = None,
    live_native_steps: int | None = None,
    focus_uids: set[str] | None = None,
    lock_timeout_s: float = 1.0,
) -> dict[str, Any]:
    """Bounded non-blocking read-only snapshot of Twin sync status and unmerged object states."""
    unavailable = {
        "twin_available": False,
        "twin_snapshot_id": None,
        "live_snapshot_id": live_snapshot_id,
        "twin_state_version": None,
        "live_state_version": live_state_version,
        "in_sync_version": None,
        "age_steps": None,
        "pending_count": None,
        "rows": {},
    }
    if twin is None:
        return unavailable

    cv = getattr(twin, "cv", None)
    acquired = False
    if cv is not None and hasattr(cv, "acquire"):
        try:
            acquired = bool(cv.acquire(timeout=lock_timeout_s))
        except TypeError:
            acquired = bool(cv.acquire(blocking=False))
        if not acquired:
            return {**unavailable, "twin_busy": True}

    try:
        twin_sid = getattr(twin, "snapshot_id", None)
        twin_ver = getattr(twin, "state_version", None)
        # HostTwin stores singular `native_step`; support `native_steps` for mocks.
        twin_step = getattr(twin, "native_step", None)
        if twin_step is None:
            twin_step = getattr(twin, "native_steps", None)
        # HostTwin tracks lag via len(self.ids) - self.covered.
        ids_obj = getattr(twin, "ids", None)
        covered_obj = getattr(twin, "covered", None)
        if (isinstance(ids_obj, (list, tuple, set, dict))
                and isinstance(covered_obj, int) and not isinstance(covered_obj, bool)):
            pending_count = max(0, len(ids_obj) - covered_obj)
        else:
            pending = getattr(twin, "pending", None)
            pending_count = (
                len(pending) if isinstance(pending, (list, tuple, dict, set))
                else (int(pending) if isinstance(pending, int) and not isinstance(pending, bool) else (1 if pending else 0))
            )
        raw_rows = getattr(twin, "rows", None) or {}
        rows_out: dict[str, dict[str, Any]] = {}
        for uid, row in raw_rows.items():
            if not isinstance(row, dict) or row.get("merged_into"):
                continue
            focused = bool(focus_uids and str(uid) in focus_uids)
            if not _audit_row_visible(row, focused):
                continue
            xyz_clean = _safe_float_list(row.get("xyz_m"), 3, digits=4)
            sz_clean = _safe_float_list(row.get("size_m"), 3, positive=True, digits=4)
            q_clean = _safe_float_list(row.get("quaternion_wxyz"), 4, digits=5)
            rows_out[str(uid)] = {
                "uid": str(uid),
                "label": row.get("label"),
                "xyz_m": xyz_clean,
                "size_m": sz_clean,
                "quaternion_wxyz": q_clean,
                "upright_tilt_deg": upright_tilt_deg(q_clean),
                "support_state": row.get("support_state"),
                "supported_by_uid": row.get("supported_by_uid"),
                "held_by": row.get("held_by"),
                "tracking": row.get("tracking"),
                "quality": row.get("quality"),
                "pose_valid": bool(row.get("pose_valid", True) and xyz_clean is not None),
                "visible_cameras": list(row.get("visible_cameras") or ()),
                "measurement_snapshot": row.get("measurement_snapshot"),
            }
    except Exception:
        return unavailable
    finally:
        if acquired and cv is not None and hasattr(cv, "release"):
            try:
                cv.release()
            except Exception:
                pass

    age_steps = None
    if (isinstance(live_native_steps, int) and isinstance(twin_step, int)
            and not isinstance(live_native_steps, bool) and not isinstance(twin_step, bool)):
        age_steps = max(0, live_native_steps - twin_step)
    return {
        "twin_available": True,
        "twin_snapshot_id": twin_sid,
        "live_snapshot_id": live_snapshot_id,
        "twin_state_version": twin_ver,
        "live_state_version": live_state_version,
        "in_sync_version": (twin_ver == live_state_version) if (twin_ver is not None and live_state_version is not None) else None,
        "age_steps": age_steps,
        "pending_count": pending_count,
        "rows": rows_out,
    }


def _label_tile(img: Image.Image, title: str, target_size: tuple[int, int] = (400, 300)) -> Image.Image:
    w, h = target_size
    bar_h = 22
    canvas = Image.new("RGB", (w, h + bar_h), (24, 24, 24))
    resized = img.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    canvas.paste(resized, (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 4), title[:58], fill=(245, 245, 245))
    return canvas


def _make_grid(tiles: list[Image.Image], cols: int = 2) -> Image.Image:
    if not tiles:
        return Image.new("RGB", (1, 1), (0, 0, 0))
    cols = max(1, min(cols, len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    tw, th = tiles[0].size
    grid = Image.new("RGB", (tw * cols, th * rows), (16, 16, 16))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        grid.paste(tile, (c * tw, r * th))
    return grid


def _to_jpeg_bytes(img: Image.Image, quality: int = 90) -> bytes:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _detect_changed_rois(live_arr: np.ndarray, init_arr: np.ndarray, max_rois: int = 3) -> list[tuple[int, int, int, int]]:
    """Rank interior changes first, then border changes, by pixel area within each group."""
    if live_arr.shape != init_arr.shape or live_arr.ndim != 3:
        return []
    h, w = live_arr.shape[:2]
    if h == 0 or w == 0:
        return []
    diff = np.abs(live_arr.astype(np.int16) - init_arr.astype(np.int16)).mean(axis=2)
    mask = (diff > 18.0).astype(np.uint8)
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    min_area = max(80, int(0.0005 * h * w))
    for idx in range(1, num):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        pad_x = max(24, bw // 3)
        pad_y = max(24, bh // 3)
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(w, x + bw + pad_x)
        y1 = min(h, y + bh + pad_y)
        if x1 - x0 < 120:
            cx = (x0 + x1) // 2
            x0, x1 = max(0, cx - 60), min(w, cx + 60)
        if y1 - y0 < 90:
            cy = (y0 + y1) // 2
            y0, y1 = max(0, cy - 45), min(h, cy + 45)
        touches_border = x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2
        boxes.append((touches_border, -area, (x0, y0, x1, y1)))
    boxes.sort(key=lambda item: item[:2])
    return [box for _, _, box in boxes[:max_rois]]


def build_before_after_zoom_plate(
    live_bytes: bytes,
    initial_bytes: bytes,
    camera_name: str,
) -> bytes | None:
    """Render side-by-side LIVE vs INITIAL(t=0) magnified changed-ROI crops (pure RGB)."""
    try:
        live_img = Image.open(BytesIO(live_bytes)).convert("RGB")
        init_img = Image.open(BytesIO(initial_bytes)).convert("RGB")
        live_arr = np.asarray(live_img)
        init_arr = np.asarray(init_img)
        rois = _detect_changed_rois(live_arr, init_arr)
        if not rois:
            return None
        tiles: list[Image.Image] = []
        for idx, (x0, y0, x1, y1) in enumerate(rois, start=1):
            tiles.append(_label_tile(live_img.crop((x0, y0, x1, y1)), f"LIVE {camera_name.upper()} CHANGED ROI #{idx} (ZOOM)", (400, 300)))
            tiles.append(_label_tile(init_img.crop((x0, y0, x1, y1)), f"INITIAL(t=0) {camera_name.upper()} SAME ROI #{idx}", (400, 300)))
        return _to_jpeg_bytes(_make_grid(tiles, cols=2), quality=92)
    except Exception:
        return None


def _live_zoom_plate(live: bytes, camera: str, calibration: dict, arms: dict, initial: bytes | None) -> bytes | None:
    """Use reference pixels only to select regions. Render every tile from live RGB."""
    from twin_rua.services.twin.reconstruct import project

    img = Image.open(BytesIO(live)).convert("RGB")
    tiles = []
    if calibration.get("intrinsic_K") is not None and calibration.get("T_world_from_optical") is not None:
        for name, arm in arms.items():
            xyz = (arm.get("control_pose") or {}).get("position")
            pixel = project({**calibration, "image_size": img.size[::-1]}, xyz) if xyz is not None else None
            if pixel is not None:
                y, x = pixel
                box = (max(0, x - 100), max(0, y - 75), min(img.width, x + 100), min(img.height, y + 75))
                tiles.append(_label_tile(img.crop(box), f"LIVE {camera.upper()} {name.upper()} GRIPPER"))
    if initial:
        reference = Image.open(BytesIO(initial)).convert("RGB")
        for idx, box in enumerate(_detect_changed_rois(np.asarray(img), np.asarray(reference)), 1):
            tiles.append(_label_tile(img.crop(box), f"LIVE {camera.upper()} CHANGED ROI #{idx}"))
    return _to_jpeg_bytes(_make_grid(tiles), quality=92) if tiles else None


def _grasp_pixel(size, calibration, xyz):
    from twin_rua.services.twin.reconstruct import project

    if xyz is None or not calibration or calibration.get("intrinsic_K") is None:
        return None
    tf = np.asarray(calibration.get("T_world_from_optical"), dtype=float)
    if tf.shape != (4, 4) or (np.asarray(xyz) - tf[:3, 3]) @ tf[:3, 2] <= .01:
        return None
    return project({**calibration, "image_size": size[::-1]}, xyz)


def _jaw_pad_box(size, calibration, xyz):
    """Keep the whole pinch region in view, including when the site is off-camera."""
    w, h = size
    pixel = _grasp_pixel(size, calibration, xyz)
    if pixel is not None:
        y, x = pixel
        dx, dy = round(.28 * w), round(.34 * h)
        if dx <= x <= w - dx and dy <= y <= h - dy:
            return x - dx, y - dy, x + dx, y + dy
    # On both X5 wrists the site projects to (319.5, 311.3) at 640 x 480.
    return round(.22 * w), round(.30 * h), round(.78 * w), round(.98 * h)


def _zoom_tile(img, box, title):
    crop = img.crop(box)
    return _label_tile(crop, title, (round(crop.width * 2.4), round(crop.height * 2.4)))


def _lift_zoom_plate(camera, frames, calibrations, poses):
    before, after = (Image.open(BytesIO(data)).convert("RGB") for data in frames)
    if before.size != after.size:
        return None
    w, h = before.size
    if camera == "head":
        pixels = [_grasp_pixel(before.size, cal, xyz) for cal, xyz in zip(calibrations, poses)]
        if None in pixels:
            boxes = _detect_changed_rois(np.asarray(after), np.asarray(before), max_rois=1)
            if not boxes:
                return None
            box = boxes[0]
        else:
            ys, xs = zip(*pixels)
            box = (max(0, min(xs) - 110), max(0, min(ys) - 90),
                   min(w, max(xs) + 110), min(h, max(ys) + 90))
        boxes = [box, box]
        region = "HEAD GRASP ROI ZOOM"
    else:
        boxes = [_jaw_pad_box(before.size, cal, xyz) for cal, xyz in zip(calibrations, poses)]
        region = f"{camera.upper()} JAW PAD ZOOM"
    tiles = [_zoom_tile(before, boxes[0], f"BEFORE LIFT ({region})"),
             _zoom_tile(after, boxes[1], f"AFTER LIFT ({region})")]
    return _to_jpeg_bytes(_make_grid(tiles, cols=2), quality=92)


def project_twin_overlay(
    rgb_bytes: bytes,
    camera_cal: dict[str, Any] | None,
    rows: dict[str, dict[str, Any]],
    *,
    focus_uids: set[str] | None = None,
) -> tuple[bytes, dict[str, tuple[int, int, int, int]]]:
    """Project Twin 3D OBB wireframes/bboxes onto a copy of raw RGB; never invent missing dimensions."""
    img = Image.open(BytesIO(rgb_bytes)).convert("RGB")
    w_img, h_img = img.size
    draw = ImageDraw.Draw(img)
    projected_boxes: dict[str, tuple[int, int, int, int]] = {}
    if not isinstance(camera_cal, dict) or camera_cal.get("intrinsic_K") is None or camera_cal.get("T_world_from_optical") is None:
        return _to_jpeg_bytes(img, quality=90), projected_boxes

    try:
        K = np.asarray(camera_cal["intrinsic_K"], dtype=float)
        T = np.asarray(camera_cal["T_world_from_optical"], dtype=float)
    except (TypeError, ValueError):
        return _to_jpeg_bytes(img, quality=90), projected_boxes
    if K.shape != (3, 3) or T.shape != (4, 4) or not (np.isfinite(K).all() and np.isfinite(T).all()):
        return _to_jpeg_bytes(img, quality=90), projected_boxes
    if float(K[0, 0]) <= 0.0 or float(K[1, 1]) <= 0.0:
        return _to_jpeg_bytes(img, quality=90), projected_boxes

    R_cam = T[:3, :3]
    t_cam = T[:3, 3]

    def _proj(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pc = (pts - t_cam) @ R_cam
        z = pc[:, 2]
        zs = np.where(np.abs(z) > 1e-6, z, 1e-6)
        u = K[0, 0] * (pc[:, 0] / zs) + K[0, 2]
        v = K[1, 1] * (pc[:, 1] / zs) + K[1, 2]
        return np.column_stack((u, v)), z

    palette = [(0, 235, 255), (255, 215, 0), (80, 255, 110), (255, 120, 210), (255, 150, 50)]
    for idx, (uid, row) in enumerate(sorted(rows.items())):
        if not isinstance(row, dict):
            continue
        is_focus = bool(focus_uids and uid in focus_uids)
        if not _audit_row_visible(row, is_focus):
            continue
        color = (255, 240, 0) if is_focus else palette[idx % len(palette)]
        width = 3 if is_focus else 2
        xyz_clean = _safe_float_list(row.get("xyz_m"), 3, digits=6)
        if xyz_clean is None:
            continue
        center = np.asarray(xyz_clean, dtype=float)
        c_uv, c_z = _proj(center[None, :])
        if float(c_z[0]) <= 0.02:
            continue
        cu, cv_ = float(c_uv[0, 0]), float(c_uv[0, 1])
        sz_clean = _safe_float_list(row.get("size_m"), 3, positive=True, digits=6)
        q_clean = _safe_float_list(row.get("quaternion_wxyz"), 4, digits=8)
        label = str(row.get("label") or "")[:24]
        tag = f"{uid}:{label}" if label else uid
        if sz_clean is None or q_clean is None or float(np.linalg.norm(np.asarray(q_clean, float))) <= 1e-6:
            if 0 <= cu < w_img and 0 <= cv_ < h_img:
                draw.ellipse([cu - 5, cv_ - 5, cu + 5, cv_ + 5], outline=(255, 80, 80), width=2)
                draw.text((min(w_img - 90, int(cu) + 6), max(2, int(cv_) - 12)), f"{uid} unprojectable", fill=(255, 80, 80))
            continue

        half = np.asarray(sz_clean, dtype=float) * 0.5
        qn = np.asarray(q_clean, dtype=float)
        qn = qn / float(np.linalg.norm(qn))
        rot = Rotation.from_quat([qn[1], qn[2], qn[3], qn[0]]).as_matrix()
        signs = np.array([[sx, sy, sz_] for sx in (-1, 1) for sy in (-1, 1) for sz_ in (-1, 1)], dtype=float)
        corners = center[None, :] + (signs * half[None, :]) @ rot.T
        uvs, zs = _proj(corners)
        if not np.all(zs > 0.02):
            continue
        x0 = max(0, int(math.floor(float(uvs[:, 0].min()))))
        y0 = max(0, int(math.floor(float(uvs[:, 1].min()))))
        x1 = min(w_img - 1, int(math.ceil(float(uvs[:, 0].max()))))
        y1 = min(h_img - 1, int(math.ceil(float(uvs[:, 1].max()))))
        if x1 <= x0 or y1 <= y0:
            continue
        projected_boxes[uid] = (x0, y0, x1, y1)
        for a, b in _OBB_EDGES:
            draw.line([(float(uvs[a, 0]), float(uvs[a, 1])), (float(uvs[b, 0]), float(uvs[b, 1]))], fill=color, width=width)
        tx = max(2, min(w_img - 120, x0))
        ty = max(2, y0 - 14)
        draw.rectangle([tx - 1, ty - 1, min(w_img - 1, tx + len(tag) * 6 + 4), ty + 12], fill=(20, 20, 20))
        draw.text((tx + 1, ty), tag, fill=color)

    return _to_jpeg_bytes(img, quality=90), projected_boxes


def build_focus_uid_crop_plate(
    raw_bytes: bytes,
    overlay_bytes: bytes,
    boxes_by_uid: dict[str, tuple[int, int, int, int]],
    focus_uids: list[str],
    camera_name: str,
) -> bytes | None:
    """Build ~2.5x magnified side-by-side RAW vs TWIN OVERLAY crops around up to 4 requested UIDs."""
    try:
        raw_img = Image.open(BytesIO(raw_bytes)).convert("RGB")
        ov_img = Image.open(BytesIO(overlay_bytes)).convert("RGB")
        w, h = raw_img.size
        tiles: list[Image.Image] = []
        for uid in focus_uids[:4]:
            box = boxes_by_uid.get(uid)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            bw, bh = max(1, x1 - x0), max(1, y1 - y0)
            pad_x, pad_y = max(36, bw), max(36, bh)
            cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
            cx1, cy1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
            if cx1 - cx0 < 120:
                cx = (cx0 + cx1) // 2
                cx0, cx1 = max(0, cx - 60), min(w, cx + 60)
            if cy1 - cy0 < 90:
                cy = (cy0 + cy1) // 2
                cy0, cy1 = max(0, cy - 45), min(h, cy + 45)
            tiles.append(_label_tile(raw_img.crop((cx0, cy0, cx1, cy1)), f"RAW {camera_name.upper()} ZOOM: {uid}", (400, 300)))
            tiles.append(_label_tile(ov_img.crop((cx0, cy0, cx1, cy1)), f"TWIN OVERLAY {camera_name.upper()} ZOOM: {uid}", (400, 300)))
        if not tiles:
            return None
        return _to_jpeg_bytes(_make_grid(tiles, cols=2), quality=92)
    except Exception:
        return None


def _extract_json_object(text: str) -> dict[str, Any] | None:
    s = str(text or "").strip()
    if not s:
        return None
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            s = "\n".join(lines[1:-1]).strip()
        else:
            return None
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        return None
    return None


def _extract_dict_response_text(data: dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"]
    chunks: list[str] = []
    output = data.get("output")
    if isinstance(output, (list, tuple)):
        for item in output:
            if isinstance(item, dict) and item.get("type") == "message":
                content = item.get("content")
                if isinstance(content, (list, tuple)):
                    for part in content:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            chunks.append(part["text"])
    if chunks:
        return "\n".join(chunks)
    choices = data.get("choices")
    if isinstance(choices, (list, tuple)):
        for choice in choices:
            msg = choice.get("message") if isinstance(choice, dict) else None
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                chunks.append(msg["content"])
    if chunks:
        return "\n".join(chunks)
    return ""


def _iter_sse_events(text: str):
    """Group SSE event/data fields by blank lines (joining multiline JSON, with per-line fallback for compact streams)."""
    def _emit(event_name: str, data_lines: list[str]):
        if not data_lines:
            if event_name:
                yield event_name, ""
            return
        joined = "\n".join(data_lines).strip()
        if len(data_lines) == 1:
            yield event_name, joined
            return
        try:
            json.loads(joined)
        except ValueError:
            for item in data_lines:
                yield event_name, item.strip()
        else:
            yield event_name, joined

    event_name = ""
    data_lines: list[str] = []
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not raw_line.strip():
            if event_name or data_lines:
                yield from _emit(event_name, data_lines)
                event_name = ""
                data_lines = []
            continue
        stripped = raw_line.lstrip()
        if stripped.startswith("event:"):
            event_name = stripped[6:].strip()
        elif stripped.startswith("data:"):
            val = stripped[5:]
            if val.startswith(" "):
                val = val[1:]
            data_lines.append(val)
    if event_name or data_lines:
        yield from _emit(event_name, data_lines)


def _extract_response_text(raw: Any) -> str:
    if isinstance(raw, dict):
        return _extract_dict_response_text(raw)
    if isinstance(raw, (bytes, bytearray, memoryview)):
        text = bytes(raw).decode("utf-8-sig", errors="replace").strip()
    elif isinstance(raw, str):
        text = raw.lstrip("\ufeff").strip()
    else:
        return ""
    if not text:
        return ""
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if isinstance(data, dict):
            extracted = _extract_dict_response_text(data)
            if extracted:
                return extracted
    # SSE stream: pick ONE authoritative representation (response.completed > output_text.done > deltas).
    completed_texts: list[str] = []
    done_texts: list[str] = []
    delta_chunks: list[str] = []
    for _, payload in _iter_sse_events(text):
        if not payload or payload == "[DONE]":
            continue
        try:
            ev = json.loads(payload)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        etype = ev.get("type")
        if etype == "response.completed":
            resp = ev.get("response")
            if isinstance(resp, dict):
                msg_parts = []
                resp_output = resp.get("output")
                if isinstance(resp_output, (list, tuple)):
                    for item in resp_output:
                        if isinstance(item, dict) and item.get("type") == "message":
                            part_content = item.get("content")
                            if isinstance(part_content, (list, tuple)):
                                for part in part_content:
                                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                                        msg_parts.append(part["text"])
                if msg_parts:
                    completed_texts.append("\n".join(msg_parts))
                elif isinstance(resp.get("output_text"), str) and resp["output_text"].strip():
                    completed_texts.append(resp["output_text"])
        elif etype == "response.output_text.done" and isinstance(ev.get("text"), str):
            done_texts.append(ev["text"])
        elif etype == "response.output_text.delta" and isinstance(ev.get("delta"), str):
            delta_chunks.append(ev["delta"])
    if completed_texts:
        return completed_texts[-1]
    if done_texts:
        return done_texts[-1]
    if delta_chunks:
        return "".join(delta_chunks)
    return text


def _valid_confidence(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f) or not (0.0 <= f <= 1.0):
        return None
    return round(f, 3)


def _validate_completion_json(obj: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    verdict_raw = obj.get("verdict")
    if not isinstance(verdict_raw, str):
        return None
    verdict = verdict_raw.strip().casefold()
    if verdict not in {"accept", "reject", "uncertain"}:
        return None
    conf = _valid_confidence(obj.get("confidence"))
    if conf is None:
        return None
    vis_raw = obj.get("visual_evidence")
    if not isinstance(vis_raw, str) or not vis_raw.strip():
        return None
    if "fix_plan" not in obj or not isinstance(obj.get("fix_plan"), str):
        return None
    raw_issues = obj.get("issues")
    if not isinstance(raw_issues, list):
        return None
    issues: list[dict[str, Any]] = []
    valid_kinds = {"object", "placement", "orientation", "support", "held", "occlusion", "arm_return", "other"}
    valid_sev = {"minor", "major", "decisive"}
    for it in raw_issues:
        if not isinstance(it, dict):
            return None
        ev = it.get("evidence")
        if not isinstance(ev, str) or not ev.strip():
            return None
        kind_raw = it.get("kind")
        sev_raw = it.get("severity")
        if not isinstance(kind_raw, str) or not isinstance(sev_raw, str):
            return None
        kind = kind_raw.strip().casefold()
        sev = sev_raw.strip().casefold()
        if kind not in valid_kinds or sev not in valid_sev:
            return None
        if verdict == "accept" and sev == "decisive":
            return None
        issues.append({
            "kind": kind,
            "severity": sev,
            "evidence": ev.strip()[:600],
        })
    return {
        "verdict": verdict,
        "confidence": conf,
        "issues": issues[:12],
        "visual_evidence": vis_raw.strip()[:1200],
        "fix_plan": obj["fix_plan"].strip()[:1000],
    }


def _validate_thin_grasp_json(obj: dict[str, Any]) -> dict[str, Any] | None:
    fields = {"verdict", "confidence", "co_motion_observed", "visual_evidence", "recommended_action"}
    if not isinstance(obj, dict) or obj.keys() != fields:
        return None
    verdict = obj["verdict"]
    confidence = _valid_confidence(obj["confidence"])
    motion = obj["co_motion_observed"]
    evidence, action = obj["visual_evidence"], obj["recommended_action"]
    if verdict not in ("grasped", "empty", "uncertain") or confidence is None:
        return None
    if motion is not None and not isinstance(motion, bool):
        return None
    if not isinstance(evidence, str) or not evidence.strip() or not isinstance(action, str):
        return None
    if bool(action.strip()) != (verdict != "grasped"):
        return None
    return dict(verdict=verdict, confidence=confidence, co_motion_observed=motion,
                visual_evidence=evidence.strip()[:1200], recommended_action=action.strip()[:600])


def _validate_audit_json(obj: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    ans_raw = obj.get("answer")
    if not isinstance(ans_raw, str) or not ans_raw.strip():
        return None
    conf = _valid_confidence(obj.get("confidence"))
    if conf is None:
        return None
    ev_raw = obj.get("evidence")
    if not isinstance(ev_raw, str) or not ev_raw.strip():
        return None
    sync_raw = obj.get("sync")
    if not isinstance(sync_raw, str):
        return None
    sync = sync_raw.strip().casefold()
    if sync not in {"in_sync", "lagging", "unavailable", "uncertain"}:
        return None
    if "recommended_check" not in obj or not isinstance(obj.get("recommended_check"), str):
        return None
    raw_objects = obj.get("objects")
    if not isinstance(raw_objects, list):
        return None
    valid_match = {"matches", "does_not_match", "unprojectable", "unclear"}
    valid_phys = {"upright", "tilted", "toppled", "occluded", "missing", "unclear"}
    valid_sup = {"on_table", "on_object", "dropped", "in_air", "unclear"}
    objects: list[dict[str, Any]] = []
    for it in raw_objects:
        if not isinstance(it, dict):
            return None
        uid_raw = it.get("uid")
        if not isinstance(uid_raw, str) or not uid_raw.strip():
            return None
        bm_raw = it.get("box_match")
        ps_raw = it.get("physical_state")
        ss_raw = it.get("support_state")
        if not (isinstance(bm_raw, str) and isinstance(ps_raw, str) and isinstance(ss_raw, str)):
            return None
        bm = bm_raw.strip().casefold()
        ps = ps_raw.strip().casefold()
        ss = ss_raw.strip().casefold()
        if bm not in valid_match or ps not in valid_phys or ss not in valid_sup:
            return None
        if "held_by" not in it:
            return None
        hb = it.get("held_by")
        if hb is None:
            hb_clean = None
        elif isinstance(hb, str) and hb.strip().casefold() in {"left", "right"}:
            hb_clean = hb.strip().casefold()
        else:
            return None
        ev = it.get("evidence")
        if not isinstance(ev, str):
            return None
        objects.append({
            "uid": uid_raw.strip(),
            "box_match": bm,
            "physical_state": ps,
            "support_state": ss,
            "held_by": hb_clean,
            "evidence": ev.strip()[:600],
        })
    return {
        "answer": ans_raw.strip()[:1200],
        "confidence": conf,
        "sync": sync,
        "objects": objects[:16],
        "evidence": ev_raw.strip()[:1200],
        "recommended_check": obj["recommended_check"].strip()[:800],
    }


_DEFAULT_TIMEOUT_S = 120.0
_VALID_EFFORTS = frozenset({"none", "low", "medium", "high"})


def _default_critic_timeout_s() -> float:
    raw = (os.environ.get("RD_VISUAL_CRITIC_TIMEOUT_S") or "").strip()
    if raw:
        try:
            val = float(raw)
            if math.isfinite(val) and val >= 5.0:
                return min(val, 600.0)
        except ValueError:
            pass
    return _DEFAULT_TIMEOUT_S


def _reasoning_and_tokens(model: str, provider_profile: str = "") -> tuple[dict[str, Any] | None, int]:
    m = str(model or "").strip()
    eff_profile = _RESPONSES_PROFILE_FALLBACK.get(str(provider_profile or "").strip(), str(provider_profile or "").strip())
    if m.startswith("gemini-"):
        suffix = m.rsplit("-", 1)[-1]
        if suffix in {"low", "medium", "high"}:
            return {"effort": suffix}, (4096 if suffix in {"medium", "high"} else 2048)
        return None, 2048

    env_effort = (os.environ.get("RD_VISUAL_CRITIC_EFFORT") or "").strip().casefold()
    requested = env_effort if env_effort in _VALID_EFFORTS else ""

    if eff_profile.startswith("minimax."):
        effort = requested if requested in {"low", "medium", "high"} else "low"
        return {"effort": effort}, (8192 if effort in {"medium", "high"} else 4096)

    if eff_profile.startswith(("deepseek.", "aliyun.")) or m.casefold().startswith("deepseek-"):
        effort = requested or "none"
        return {"effort": effort}, (2048 if effort == "none" else 8192)

    if eff_profile.startswith("moonshot."):
        effort = requested if requested in {"low", "medium", "high"} else "low"
        return {"effort": effort}, (8192 if effort in {"medium", "high"} else 4096)

    effort = requested or "low"
    tokens = 2048 if effort == "none" else (8192 if effort in {"medium", "high"} else 4096)
    return {"effort": effort}, tokens


def _resolve_responses_adapter(
    profile: str, *, timeout_s: float = _DEFAULT_TIMEOUT_S, deadline_monotonic: float | None = None
):
    eff = _RESPONSES_PROFILE_FALLBACK.get(profile, profile)
    if eff == "deepseek.chat_completions":
        from twin_rua.provider.backends.deepseek.chat_completions import DeepSeekChatCompletionsAdapter
        from twin_rua.provider.backends.deepseek.files import DeepSeekFiles

        bounded_s = max(1e-3, min(float(timeout_s), 45.0))
        release_s = min(15.0, bounded_s)

        class _CriticDeepSeekAdapter(DeepSeekChatCompletionsAdapter):
            def encode_request(self, request: dict[str, Any]):
                encoded = super().encode_request(request)
                max_out = request.get("max_output_tokens")
                if isinstance(max_out, int) and not isinstance(max_out, bool) and max_out > 0:
                    thinking_on = (encoded.body.get("thinking") or {}).get("type") != "disabled"
                    encoded.body["max_tokens"] = max(8192, max_out) if thinking_on else max_out
                return encoded

            def open_session(self, transport, base_url):
                op_dir = os.environ.get("TWIN_RUA_DEEPSEEK_FILES_STATE_DIR")
                state_dir = Path(op_dir).with_name("visual-critic-files") if op_dir else None
                return DeepSeekFiles(
                    transport,
                    base_url,
                    state_dir=state_dir,
                    release_state_dir=Path(op_dir) if op_dir else None,
                    acquire_timeout_s=bounded_s,
                    upload_timeout_s=bounded_s,
                    release_timeout_s=release_s,
                    deadline_monotonic=deadline_monotonic,
                )

        return _CriticDeepSeekAdapter()
    try:
        return build_provider_adapter(eff, client_protocol="responses")
    except ValueError:
        return build_provider_adapter("passthrough.responses", client_protocol="responses")


def _fit_image_bytes(data: bytes, mime: str, max_bytes: int) -> tuple[bytes, str] | None:
    if not data:
        return None
    if len(data) <= max_bytes:
        return data, mime
    try:
        img = Image.open(BytesIO(data)).convert("RGB")
        for scale, q in ((1.0, 82), (0.75, 78), (0.5, 72)):
            cand = img if scale == 1.0 else img.resize(
                (max(64, int(img.width * scale)), max(64, int(img.height * scale))),
                Image.Resampling.LANCZOS,
            )
            out = _to_jpeg_bytes(cand, quality=q)
            if len(out) <= max_bytes:
                return out, "image/jpeg"
    except Exception:
        return None
    return None


def _dict_has_provider_error(obj: dict[str, Any]) -> bool:
    if "error" in obj:
        err = obj.get("error")
        if isinstance(err, dict) or (err not in (None, False, "") and bool(err)):
            return True
    if str(obj.get("status") or "").strip().casefold() == "failed":
        return True
    etype = str(obj.get("type") or "").strip().casefold()
    if etype in ("error", "response.failed") or etype.endswith(".failed"):
        return True
    nested = obj.get("response")
    if isinstance(nested, dict) and _dict_has_provider_error(nested):
        return True
    return False


def _provider_response_error(resp: Any) -> str | None:
    """Detect explicit provider-reported failures delivered inside an HTTP 2xx payload."""
    attempts = getattr(resp, "attempts", None)
    if isinstance(attempts, (list, tuple)) and attempts:
        last = attempts[-1]
        if isinstance(last, dict) and (resp_err := last.get("response_error")):
            code = str(resp_err.get("code") or "").strip().casefold() if isinstance(resp_err, dict) else ""
            # Malformed structural JSON (e.g. non-list choices) should fall through to format retry
            # unless the raw body itself contains an explicit provider error envelope.
            if code != "provider_malformed_response":
                return "provider_response_error"
    body = getattr(resp, "body", None)
    if isinstance(body, dict):
        return "provider_response_error" if _dict_has_provider_error(body) else None
    if isinstance(body, (bytes, bytearray, memoryview)):
        text = bytes(body).decode("utf-8-sig", "replace").strip()
    elif isinstance(body, str):
        text = body.lstrip("\ufeff").strip()
    else:
        return None
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except Exception:
        parsed = None
    if isinstance(parsed, dict):
        return "provider_response_error" if _dict_has_provider_error(parsed) else None
    for event_name, payload in _iter_sse_events(text):
        ev_name = event_name.casefold()
        if ev_name in ("error", "response.failed") or ev_name.endswith(".failed") or ev_name.endswith(".error"):
            return "provider_response_error"
        if not payload or payload == "[DONE]":
            continue
        try:
            ev = json.loads(payload)
        except Exception:
            continue
        if isinstance(ev, dict) and _dict_has_provider_error(ev):
            return "provider_response_error"
    return None


class VisualCritic:
    """Stateless, zero-history multimodal visual critic opening a fresh client on every call."""

    def __init__(
        self,
        provider_url: str | None,
        model: str | None,
        api_key: str | None,
        provider_profile: str | None = None,
        *,
        tracer: Any = None,
        timeout_s: float | None = None,
        audit_cooldown_s: float = 2.0,
        audit_limit: int = 16,
        output_dir: Path | str | None = None,
        client_factory: Any = None,
    ) -> None:
        self.provider_url = (provider_url or "").strip()
        self.model = (model or "").strip()
        self._api_key = api_key or ""
        self.provider_profile = (provider_profile or "passthrough.responses").strip()
        self.tracer = tracer
        self.timeout_s = _default_critic_timeout_s() if timeout_s is None else float(timeout_s)
        self.audit_cooldown_s = float(audit_cooldown_s)
        self.audit_limit = int(audit_limit)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self._client_factory = client_factory
        self._lock = threading.Lock()
        self._audit_count = 0
        self._last_audit_monotonic = 0.0
        self._thin_grasp_audit_count = 0
        try:
            self.thin_grasp_audit_limit = int(os.environ.get("RD_THIN_CRITIC_LIMIT", "6") or 6)
        except ValueError:
            self.thin_grasp_audit_limit = 0

    def close(self) -> None:
        return None

    def _resolve_token(self) -> str:
        # Strict credential isolation:
        # - Under TWIN_RUA_METRICS_ONLY=1, use ONLY the parent-memory upstream credential (fail closed if absent).
        # - Never send the local gateway's TWIN_RUA_SESSION_TOKEN directly to external provider_url.
        session_tok = (os.environ.get("TWIN_RUA_SESSION_TOKEN") or "").strip()
        if enabled("TWIN_RUA_METRICS_ONLY"):
            from twin_rua.provider import gateway as _gw
            upstream = (getattr(_gw, "_episode_upstream_key", "") or "").strip()
            if not upstream or (session_tok and upstream == session_tok):
                return ""
            return upstream
        tok = (self._api_key or "").strip()
        if session_tok and tok == session_tok:
            return ""
        return tok

    def _log_record(self, record: dict[str, Any]) -> None:
        if self.output_dir is None:
            return
        try:
            with self._lock:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                path = self.output_dir / "visual_critic.jsonl"
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(_scrub_forbidden(record), ensure_ascii=False, allow_nan=False) + "\n")
        except Exception:
            pass

    def _run_fresh_request(
        self,
        *,
        mode: str,
        system_prompt: str,
        user_text: str,
        live_attachments: list[tuple[str, bytes, str]],
        aux_attachments: list[tuple[str, bytes, str]],
        validator: Any,
    ) -> CriticResult:
        started = time.monotonic()
        if not self.provider_url or not self.model:
            return CriticResult(available=False, mode=mode, error="critic_not_configured")
        token = self._resolve_token()
        if not token:
            return CriticResult(available=False, mode=mode, error="missing_credentials")

        content: list[dict[str, Any]] = [{"type": "input_text", "text": user_text}]
        total_bytes = 0
        attached = 0
        live_attached = 0

        # Always reserve capacity for live raw RGB photos FIRST (never submit text-only / initial-only!)
        per_live_cap = max(512 * 1024, (_MAX_IMAGE_BYTES // 2) // max(1, len(live_attachments)))
        for label, data, mime in live_attachments:
            if attached >= _MAX_IMAGES:
                break
            fitted = _fit_image_bytes(data, mime, min(per_live_cap, _MAX_IMAGE_BYTES - total_bytes))
            if fitted is None:
                continue
            fdata, fmime = fitted
            total_bytes += len(fdata)
            attached += 1
            live_attached += 1
            b64 = base64.b64encode(fdata).decode("ascii")
            content.append({"type": "input_text", "text": f"[Image {attached}: {label}]"})
            content.append({"type": "input_image", "image_url": f"data:{fmime};base64,{b64}"})

        if live_attached == 0:
            return CriticResult(available=False, mode=mode, error="no_usable_live_rgb")

        for label, data, mime in aux_attachments:
            if attached >= _MAX_IMAGES:
                break
            rem = _MAX_IMAGE_BYTES - total_bytes
            if rem < 64 * 1024:
                break
            fitted = _fit_image_bytes(data, mime, min(1500 * 1024, rem))
            if fitted is None:
                continue
            fdata, fmime = fitted
            total_bytes += len(fdata)
            attached += 1
            b64 = base64.b64encode(fdata).decode("ascii")
            content.append({"type": "input_text", "text": f"[Image {attached}: {label}]"})
            content.append({"type": "input_image", "image_url": f"data:{fmime};base64,{b64}"})

        reasoning, max_tokens = _reasoning_and_tokens(self.model, self.provider_profile)
        body: dict[str, Any] = {
            "model": self.model,
            "instructions": system_prompt,
            "input": [{"type": "message", "role": "user", "content": content}],
            "stream": False,
            "store": False,
            "max_output_tokens": max_tokens,
        }
        if reasoning is not None:
            body["reasoning"] = reasoning

        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

        client = None
        retry_timer = None
        log_fields: dict[str, Any] = {}
        timeout_s = min(self.timeout_s, 30.0) if mode == "thin_grasp_audit" else self.timeout_s
        deadline = started + timeout_s

        def _make_client(req_timeout_s: float) -> Any:
            if self._client_factory is not None:
                return self._client_factory(
                    provider_url=self.provider_url,
                    provider_profile=self.provider_profile,
                    timeout_s=req_timeout_s,
                    tracer=self.tracer,
                )
            adapter = _resolve_responses_adapter(
                self.provider_profile, timeout_s=req_timeout_s, deadline_monotonic=deadline
            )
            return ModelClient(
                self.provider_url,
                adapter=adapter,
                context_manager=ContextManager(create_context_policy("identity")),
                request_timeout_s=req_timeout_s,
                max_retries=0,
                tracer=self.tracer,
                deadline_monotonic=deadline,
            )

        try:
            client = _make_client(timeout_s)
            for attempt in range(2):
                raw_responses: list[Any] = []
                if isinstance(client, _REAL_MODEL_CLIENT):
                    try:
                        resp = client.request(body, headers=headers, on_response=raw_responses.append)
                    except (ValueError, TypeError, KeyError):
                        if raw_responses and 200 <= int(raw_responses[-1].status) < 300:
                            resp = raw_responses[-1]
                        else:
                            raise
                else:
                    resp = client.request(body, headers=headers)
                if not (200 <= int(resp.status) < 300):
                    elapsed = time.monotonic() - started
                    res = CriticResult(available=False, mode=mode, error=f"http_{resp.status}", latency_s=elapsed, model=self.model)
                    break
                raw_resp = raw_responses[-1] if raw_responses else None
                provider_err = _provider_response_error(raw_resp) if raw_resp is not None else None
                if provider_err is None:
                    provider_err = _provider_response_error(resp)
                if provider_err is not None:
                    elapsed = time.monotonic() - started
                    res = CriticResult(available=False, mode=mode, error=provider_err, latency_s=elapsed, model=self.model)
                    break
                parsed = _extract_json_object(_extract_response_text(resp.body))
                validated = validator(parsed) if parsed is not None else None
                elapsed = time.monotonic() - started
                if validated is not None:
                    res = CriticResult(available=True, mode=mode, result=validated, latency_s=elapsed, model=self.model)
                    log_fields["attached_images"] = attached
                    break
                if mode == "thin_grasp_audit" or attempt or elapsed >= timeout_s * 0.75:
                    res = CriticResult(available=False, mode=mode, error="malformed_critic_json", latency_s=elapsed, model=self.model)
                    break

                reminder = {
                    "type": "input_text",
                    "text": "Previous reply was not valid JSON matching the required schema. Reply with ONLY "
                            "one valid JSON object matching the exact schema, no markdown fences or extra text.",
                }
                body = {**body, "input": [{**body["input"][0], "content": [*content, reminder]}]}
                if self._client_factory is None:
                    if hasattr(client, "close"):
                        try:
                            client.close()
                        except Exception:
                            pass
                    client = None
                    elapsed_after_close = time.monotonic() - started
                    remaining_s = deadline - (started + elapsed_after_close)
                    if remaining_s <= 0.0 or elapsed_after_close >= timeout_s * 0.75:
                        res = CriticResult(available=False, mode=mode, error="malformed_critic_json", latency_s=elapsed_after_close, model=self.model)
                        break
                    client = _make_client(remaining_s)
                else:
                    remaining_s = timeout_s - elapsed
                if hasattr(client, "cancel"):
                    retry_timer = threading.Timer(remaining_s, client.cancel)
                    retry_timer.start()
                log_fields["retried_malformed_json"] = True
        except Exception as exc:
            elapsed = time.monotonic() - started
            res = CriticResult(available=False, mode=mode, error=f"{type(exc).__name__}", latency_s=elapsed, model=self.model)
        finally:
            if retry_timer is not None:
                retry_timer.cancel()
            if client is not None and hasattr(client, "close"):
                try:
                    client.close()
                except Exception:
                    pass
        self._log_record({"ts": time.time(), **log_fields, **res.to_payload()})
        return res

    def completion(
        self,
        *,
        instruction: str,
        live_images: list[tuple[str, bytes, str]],
        initial_images: dict[str, tuple[bytes, str]] | None = None,
        live_calibration: dict[str, dict[str, Any]] | None = None,
        initial_calibration: dict[str, dict[str, Any]] | None = None,
    ) -> CriticResult:
        """Fresh zero-history submission review: ONLY raw multi-view photos + fixed-camera zoom diff plates + task instruction."""
        try:
            live_att: list[tuple[str, bytes, str]] = []
            aux_att: list[tuple[str, bytes, str]] = []
            live_map: dict[str, tuple[bytes, str]] = {}
            for item in (live_images or ()):
                if not isinstance(item, (tuple, list)) or len(item) != 3:
                    continue
                cam, data, mime = item
                if not data:
                    continue
                live_att.append((f"LIVE {str(cam).upper()} RAW RGB", data, str(mime)))
                live_map[str(cam)] = (data, str(mime))

            # Pure-RGB initial vs live magnified changed-ROI plates ONLY on verified fixed cameras (never moving wrists).
            if isinstance(initial_images, dict):
                lcal = live_calibration if isinstance(live_calibration, dict) else {}
                ical = initial_calibration if isinstance(initial_calibration, dict) else {}
                has_cal = (live_calibration is not None or initial_calibration is not None)
                fixed_cams = sorted(
                    (
                        c for c in live_map
                        if c in initial_images and _is_fixed_camera(c, lcal.get(c), ical.get(c), require_cal=has_cal)
                    ),
                    key=lambda c: (0 if c == "head" else 1, c),
                )
                for cam in fixed_cams[:1]:
                    init_entry = initial_images.get(cam)
                    if isinstance(init_entry, (tuple, list)) and len(init_entry) >= 1 and init_entry[0]:
                        plate = build_before_after_zoom_plate(live_map[cam][0], init_entry[0], cam)
                        if plate is not None:
                            aux_att.append((f"LIVE vs INITIAL(t=0) {cam.upper()} CHANGED-ROI ZOOM", plate, "image/jpeg"))

            user_text = (
                "## Official Task Instruction (Every Visibly Checkable Clause Must Be Satisfied)\n"
                f"{str(instruction or '').strip()}\n\n"
                "Inspect ONLY the attached raw multi-view photos and magnified changed-ROI crops, "
                "and emit the required JSON verdict."
            )
            return self._run_fresh_request(
                mode="completion",
                system_prompt=_COMPLETION_SYSTEM_PROMPT,
                user_text=user_text,
                live_attachments=live_att,
                aux_attachments=aux_att,
                validator=_validate_completion_json,
            )
        except Exception as exc:
            return CriticResult(available=False, mode="completion", error=f"preprocess_{type(exc).__name__}")

    def thin_grasp_audit(
        self,
        *,
        arm: str,
        before_images: dict[str, tuple[bytes, str]],
        after_images: dict[str, tuple[bytes, str]],
        before_calibration: dict[str, dict[str, Any]] | None = None,
        after_calibration: dict[str, dict[str, Any]] | None = None,
        before_pose_xyz: list[float] | None = None,
        after_pose_xyz: list[float] | None = None,
        deadband_max_m: float = 0.0024,
        candidate_summary: list[dict[str, Any]] | None = None,
    ) -> CriticResult:
        """Compare one post-closure snapshot with the first test displacement."""
        mode = "thin_grasp_audit"
        try:
            if not self.provider_url or not self.model:
                return CriticResult(False, mode, error="critic_not_configured")
            if not self._resolve_token():
                return CriticResult(False, mode, error="missing_credentials")
            with self._lock:
                if self._thin_grasp_audit_count >= self.thin_grasp_audit_limit:
                    return CriticResult(False, mode, error="thin_grasp_audit_limit_reached")
                self._thin_grasp_audit_count += 1

            live_att, aux_att = [], []
            poses = (before_pose_xyz, after_pose_xyz)
            for camera in (f"{arm}_wrist", "head"):
                if camera not in after_images:
                    continue
                data, mime = after_images[camera]
                live_att.append((f"AFTER LIFT {camera.upper()} RAW RGB", data, mime))
                if camera not in before_images:
                    continue
                cals = ((before_calibration or {}).get(camera), (after_calibration or {}).get(camera))
                if camera == "head" and not _is_fixed_camera(camera, cals[1], cals[0], require_cal=True):
                    continue
                plate = _lift_zoom_plate(camera, (before_images[camera][0], data), cals, poses)
                if plate is not None:
                    label = "HEAD GRASP ROI" if camera == "head" else f"{camera.upper()} JAW PAD"
                    aux_att.append((f"BEFORE LIFT vs AFTER LIFT {label} ZOOM", plate, "image/jpeg"))
            if not aux_att:
                return CriticResult(False, mode, error="no_usable_lift_pair")

            delta = None
            if before_pose_xyz is not None and after_pose_xyz is not None:
                delta = (np.asarray(after_pose_xyz) - np.asarray(before_pose_xyz)).round(5).tolist()
            candidates = []
            for row in (candidate_summary or [])[:6]:
                label = str(row.get("label") or "")[:100]
                if any(term in label.casefold() for term in _FORBIDDEN_SUBSTRINGS):
                    label = ""
                candidates.append(dict(label=label, xyz_m=_safe_float_list(row.get("xyz_m"), 3),
                                       size_m=_safe_float_list(row.get("size_m"), 3, positive=True)))
            evidence = _scrub_forbidden(dict(
                arm=arm, deadband_max_m=deadband_max_m, before_pose_xyz=before_pose_xyz,
                after_pose_xyz=after_pose_xyz, delta_xyz_m=delta, candidates=candidates,
            ))
            return self._run_fresh_request(
                mode=mode, system_prompt=_THIN_GRASP_SYSTEM_PROMPT,
                user_text=json.dumps(evidence, ensure_ascii=False, allow_nan=False),
                live_attachments=live_att, aux_attachments=aux_att, validator=_validate_thin_grasp_json,
            )
        except Exception as exc:
            return CriticResult(False, mode, error=f"preprocess_{type(exc).__name__}")

    def _audit_budget_error(self, now: float) -> str | None:
        if self._audit_count >= self.audit_limit:
            return f"audit_limit_reached ({self.audit_limit})"
        if self._audit_count and now - self._last_audit_monotonic < self.audit_cooldown_s:
            wait_s = self.audit_cooldown_s - (now - self._last_audit_monotonic)
            return f"audit_cooldown_active ({wait_s:.1f}s)"
        return None

    def audit_unavailable_reason(self) -> str | None:
        """Check whether it is worth acquiring images without reserving an audit."""
        if not self.provider_url or not self.model:
            return "critic_not_configured"
        if not self._resolve_token():
            return "missing_credentials"
        with self._lock:
            return self._audit_budget_error(time.monotonic())

    def state_audit(
        self,
        *,
        question: str,
        live_images: list[tuple[str, bytes, str]],
        camera_calibration: dict[str, dict[str, Any]],
        twin_snapshot: dict[str, Any],
        measured_arms: dict[str, dict[str, Any]] | None = None,
        uids: list[str] | None = None,
        initial_images: dict[str, tuple[bytes, str]] | None = None,
        initial_calibration: dict[str, dict[str, Any]] | None = None,
    ) -> CriticResult:
        """Fresh zero-history mid-episode Twin & physical state audit (raw RGB + Twin overlays + zooms + Twin state)."""
        try:
            # Fail open BEFORE consuming audit budget or cooldown when unconfigured or missing credentials/images.
            if reason := self.audit_unavailable_reason():
                return CriticResult(available=False, mode="state_audit", error=reason)
            parsed_live: list[tuple[str, bytes, str]] = []
            for item in (live_images or ()):
                if isinstance(item, (tuple, list)) and len(item) == 3 and item[1]:
                    parsed_live.append((str(item[0]), item[1], str(item[2])))
            if not parsed_live:
                return CriticResult(available=False, mode="state_audit", error="no_usable_live_rgb")

            now = time.monotonic()
            with self._lock:
                if reason := self._audit_budget_error(now):
                    return CriticResult(available=False, mode="state_audit", error=reason)
                self._audit_count += 1
                self._last_audit_monotonic = now

            focus_list = [str(u).strip() for u in (uids or ()) if str(u).strip()]
            focus_set = set(focus_list)
            tsnap = twin_snapshot if isinstance(twin_snapshot, dict) else {}
            twin_avail = bool(tsnap.get("twin_available"))
            rows = tsnap.get("rows") if isinstance(tsnap.get("rows"), dict) else {}
            rows = {u: row for u, row in rows.items()
                    if isinstance(row, dict) and _audit_row_visible(row, u in focus_set)}
            arms = _scrub_forbidden({name: arm for name, arm in (measured_arms or {}).items()
                                     if isinstance(arm, dict)})
            cal_map = camera_calibration if isinstance(camera_calibration, dict) else {}
            ical = initial_calibration if isinstance(initial_calibration, dict) else {}

            live_att: list[tuple[str, bytes, str]] = []
            aux_att: list[tuple[str, bytes, str]] = []
            live_map: dict[str, tuple[bytes, str]] = {}
            overlay_cache: dict[str, tuple[bytes, dict[str, tuple[int, int, int, int]]]] = {}

            for cam, data, mime in parsed_live:
                live_att.append((f"LIVE {cam.upper()} RAW RGB", data, mime))
                live_map[cam] = (data, mime)

            # Projected Twin UID wireframe/bbox overlay plates
            if twin_avail and rows:
                for cam, data, _ in parsed_live:
                    cal = cal_map.get(cam)
                    if not isinstance(cal, dict) or cal.get("intrinsic_K") is None or cal.get("T_world_from_optical") is None:
                        continue
                    try:
                        ov_bytes, boxes = project_twin_overlay(data, cal, rows, focus_uids=focus_set or None)
                        overlay_cache[cam] = (ov_bytes, boxes)
                        aux_att.append((f"TWIN PROJECTED UID OVERLAY on {cam.upper()}", ov_bytes, "image/jpeg"))
                    except Exception:
                        continue

            # Magnified focus-UID crops (raw vs overlay side-by-side); fall back to fixed-camera changed-ROI zoom if none produced
            focus_plate_added = False
            if focus_list and overlay_cache:
                for cam in sorted(overlay_cache, key=lambda c: (0 if c == "head" else 1, c)):
                    ov_bytes, boxes = overlay_cache[cam]
                    crop_plate = build_focus_uid_crop_plate(live_map[cam][0], ov_bytes, boxes, focus_list, cam)
                    if crop_plate is not None:
                        aux_att.insert(0, (f"FOCUS UID MAGNIFIED RAW vs TWIN OVERLAY ({cam.upper()})", crop_plate, "image/jpeg"))
                        focus_plate_added = True
                        break
            if not focus_plate_added:
                has_cal = (camera_calibration is not None and initial_calibration is not None)
                for cam in sorted(live_map, key=lambda c: (c != "head", c)):
                    fixed = _is_fixed_camera(cam, cal_map.get(cam), ical.get(cam), require_cal=has_cal)
                    entry = (initial_images or {}).get(cam) if fixed else None
                    try:
                        plate = _live_zoom_plate(live_map[cam][0], cam, cal_map.get(cam) or {}, arms,
                                                 entry[0] if entry else None)
                    except (OSError, ValueError, TypeError, IndexError):
                        continue
                    if plate is not None:
                        aux_att.insert(0, (f"LIVE {cam.upper()} MAGNIFIED REGIONS", plate, "image/jpeg"))
                        break

            # Closed wrists need pad detail even when the head or a focus UID already has a zoom.
            for name, arm in arms.items():
                cam = f"{name}_wrist"
                if cam not in live_map or cam not in cal_map:
                    continue
                try:
                    opening = arm.get("normalized_opening")
                    if arm.get("gripper_in_close_deadband") is not True and not (
                            opening is not None and float(opening) <= .05):
                        continue
                    img = Image.open(BytesIO(live_map[cam][0])).convert("RGB")
                    box = _jaw_pad_box(img.size, cal_map[cam], (arm.get("control_pose") or {}).get("position"))
                    label = f"LIVE {cam.upper()} JAW PAD ZOOM"
                    plate = _to_jpeg_bytes(_zoom_tile(img, box, label), quality=92)
                    aux_att.insert(0, (label, plate, "image/jpeg"))
                except (OSError, ValueError, TypeError, IndexError):
                    continue

            sync_meta = _scrub_forbidden({
                "twin_available": twin_avail,
                "twin_busy": bool(tsnap.get("twin_busy", False)),
                "twin_snapshot_id": tsnap.get("twin_snapshot_id"),
                "live_snapshot_id": tsnap.get("live_snapshot_id"),
                "twin_state_version": tsnap.get("twin_state_version"),
                "live_state_version": tsnap.get("live_state_version"),
                "in_sync_version": tsnap.get("in_sync_version"),
                "age_steps": tsnap.get("age_steps"),
                "pending_count": tsnap.get("pending_count"),
            })
            ordered_uids = [u for u in focus_list if u in rows] + [u for u in sorted(rows) if u not in focus_set]
            rows_summary = _scrub_forbidden([rows[u] for u in ordered_uids[:16]])

            user_text = (
                f"## Live Measured Robot Proprioception (Sensor Ground Truth)\n{json.dumps(arms, ensure_ascii=False)}\n\n"
                f"## Agent Question To Audit\n{str(question or '').strip()[:1200]}\n\n"
                f"## Requested Focus UIDs\n{json.dumps(focus_list, ensure_ascii=False)}\n\n"
                f"## Live Twin Sync Metadata\n{json.dumps(sync_meta, ensure_ascii=False)}\n\n"
                f"## Current Twin Object States (Hypotheses To Verify Against Raw RGB)\n"
                f"{json.dumps(rows_summary, ensure_ascii=False)}\n\n"
                "Inspect the raw RGB photos first, then compare the projected Twin overlays and magnified crops, "
                "and emit the required JSON audit."
            )
            return self._run_fresh_request(
                mode="state_audit",
                system_prompt=_AUDIT_SYSTEM_PROMPT,
                user_text=user_text,
                live_attachments=live_att,
                aux_attachments=aux_att[:max(0, _MAX_IMAGES - len(live_att))],
                validator=_validate_audit_json,
            )
        except Exception as exc:
            return CriticResult(available=False, mode="state_audit", error=f"preprocess_{type(exc).__name__}")
