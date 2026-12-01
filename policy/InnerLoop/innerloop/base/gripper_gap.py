"""The finger gap measured from a wrist image, and what it says about possession.

RoboDojo fills ``<arm>_ee_joint_state`` with the last gripper command, so the policy never reads the real opening.
Each wrist camera, however, is rigid on its arm's link6 and sees both fingers, and the fingers only slide along
link6's y axis. Where each finger appears in the image is therefore a function of the gap alone. The table in
``assets/wrist_finger_silhouettes.npz`` holds, for gaps from 0.8 mm (fingers touching) to 88.8 mm (open) and for every
image row, the column interval of each finger. It is rendered offline from the robot's own finger meshes, joint
origins, wrist mount and intrinsics (:func:`render_silhouette_table`), and checked against wrist frames recorded at
known commanded widths in free space.

:func:`measure` scores every tabulated gap by the colour contrast across the predicted finger edges (inner and outer
edge of both fingers, the finger side normally darker) and returns the best gap with a confidence. It returns
``unknown`` when the edges are not visible (a dark object against dark fingers, an occluding object, a dark
background) or when the two fingers disagree and one of them is weakly located. Two fingers that are each located
well at different displacements are reported as ``asymmetric``: the fingers are driven separately, and a thing held
off the hand's centre line stops them at different places (recorded on eggs, covers and nested dolls; the finger
outlines drawn at the two readings fit the image, the outlines of a symmetric hand do not). :func:`possession`
compares the measured gap with the commanded gap: fingers that stopped wider than commanded hold something; fingers
that reached the command hold nothing thicker than the tolerance, which a thing thinner than that (a blade, a
sheet) cannot be told from. Pure numpy (PIL only for the offline renderer). Images are (480, 640, 3)
uint8 RGB arrays.
"""

from __future__ import annotations

import struct
from functools import lru_cache
from pathlib import Path

import numpy as np

TABLE = Path(__file__).with_name("assets") / "wrist_finger_silhouettes.npz"
WRIST_CAMERAS = ("cam_left_wrist", "cam_right_wrist")
#: Fingers touching (empty stop) and fully open, in mm between the finger faces.
EMPTY_STOP_MM, OPEN_GAP_MM = 0.8, 88.8
#: Pixels compared on each side of a predicted edge, after skipping MARGIN pixels at the edge itself.
WINDOW, MARGIN = 4, 1
#: An edge set must cover at least this many image rows to count.
MIN_ROWS = 8
#: Peak edge contrast above the median over all gaps; below it the gap is unknown.
MIN_CONFIDENCE = 0.06
#: The two fingers' own best gaps agree within this (mm) on a hand that holds nothing or holds a thing centred.
MAX_FINGER_DISAGREEMENT_MM = 6.0
#: Fingers that disagree by more are read as an asymmetric hand when each is located with at least this confidence
#: (twice the minimum); with a weaker finger the gap stays unknown.
ASYMMETRIC_CONFIDENCE = 0.12
#: A held thing whose fingers have closed in by at least this (mm) since the grasp is reported as slipping.
SLIP_NOTE_MM = 3.0
#: Measured gap wider than the commanded gap by more than this (mm) means the fingers stopped on something. Fingers
#: that reach the command read within 0.3 mm of it; empty closes read within 0.25 mm of the stop.
GAP_TOLERANCE_MM = 1.5


@lru_cache(maxsize=1)
def table() -> dict:
    with np.load(TABLE) as data:
        return {k: data[k] for k in data.files}


def _window_means(cs: np.ndarray, rows: np.ndarray, start: np.ndarray, stop: np.ndarray) -> np.ndarray:
    """Mean of each channel over columns [start, stop) of each row; cs is (C, H, W + 1) cumulative sums."""
    width = cs.shape[2] - 1
    a, b = np.clip(start, 0, width), np.clip(stop, 0, width)
    span = np.maximum(b - a, 1)
    return (cs[:, rows, b] - cs[:, rows, a]) / span


def edge_scores(image: np.ndarray) -> dict:
    """Per finger ('A' image-left, 'B' image-right), the mean edge contrast for every tabulated gap (NaN: no edges)."""
    t = table()
    img = np.asarray(image, dtype=np.float32)[..., :3]
    height, width = img.shape[:2]
    channels = np.concatenate([img.transpose(2, 0, 1), img.max(axis=2)[None]], axis=0)  # R, G, B, value
    cs = np.concatenate([np.zeros((4, height, 1), np.float32), np.cumsum(channels, axis=2)], axis=2)
    rows = t["rows"].astype(int)
    out = {}
    for finger in ("A", "B"):
        lo, hi = t[finger.lower()][..., 0].astype(int), t[finger.lower()][..., 1].astype(int)  # (G, R)
        present = lo >= 0
        total, count = np.zeros(lo.shape[0]), np.zeros(lo.shape[0])
        # (edge column, finger side): A's inner edge is its right end, B's its left end; outer edges opposite.
        for u, finger_left, inside_image in ((hi, True, present & (hi < width - 1)), (lo, False, present & (lo > 0))):
            r = np.broadcast_to(rows[None, :], u.shape)
            if finger_left:
                inside = _window_means(cs, r, u - MARGIN - WINDOW + 1, u - MARGIN + 1)
                outside = _window_means(cs, r, u + 1 + MARGIN, u + 1 + MARGIN + WINDOW)
            else:
                inside = _window_means(cs, r, u + MARGIN, u + MARGIN + WINDOW)
                outside = _window_means(cs, r, u - MARGIN - WINDOW, u - MARGIN)
            colour = np.sqrt(((inside[:3] - outside[:3]) ** 2).sum(axis=0)) / (255.0 * np.sqrt(3.0))
            darker = (outside[3] - inside[3]) / 255.0
            contrast = colour * np.clip(0.5 + 4.0 * darker, 0.0, 1.0)
            valid = inside_image & (u - MARGIN - WINDOW >= 0) & (u + MARGIN + WINDOW < width)
            total += np.where(valid, contrast, 0.0).sum(axis=1)
            count += valid.sum(axis=1)
        out[finger] = np.where(count >= MIN_ROWS, total / np.maximum(count, 1), np.nan)
    return out


def measure(image: np.ndarray) -> dict:
    """``{'status': 'measured'|'asymmetric'|'unknown', 'gap_mm', 'confidence', 'fingers', 'reason'?}`` for one
    wrist image.

    Each finger is located on its own (its best gap is twice its own displacement plus the empty stop), so a finger
    hidden by a dark background or an object does not void the other. With both fingers visible and agreeing the gap
    is the mean of the two; with one, that finger's reading. ``asymmetric``: both fingers well located at different
    displacements; ``gap_mm`` stays None (what it means depends on the command, see :func:`possession`),
    ``asymmetric_gap_mm`` is the distance between the finger faces (the mean of the two readings) and
    ``off_centre_mm`` how far their midpoint sits from the hand's centre line, positive toward finger A (image-left,
    link7, the p1 side of ``gripper_pose_points``).
    """
    gaps = table()["gaps_mm"]
    img = np.asarray(image)
    if img.ndim != 3 or img.shape[:2] != (480, 640):
        return {"status": "unknown", "gap_mm": None, "confidence": 0.0, "reason": f"unexpected image shape {img.shape}"}
    scores = edge_scores(img)
    fingers = {}
    for f in ("A", "B"):
        s = scores[f]
        if not np.isfinite(s).any():
            fingers[f] = {"gap_mm": None, "confidence": 0.0}
            continue
        best = int(np.nanargmax(s))
        fingers[f] = {"gap_mm": float(gaps[best]), "confidence": round(float(s[best] - np.nanmedian(s)), 3)}
    seen = [f for f in ("A", "B") if fingers[f]["gap_mm"] is not None and fingers[f]["confidence"] >= MIN_CONFIDENCE]
    result = {"status": "measured", "gap_mm": None, "confidence": 0.0, "fingers": fingers, "fingers_used": len(seen)}
    if not seen:
        result.update(status="unknown", reason="finger edges not visible (occluded, dark object or dark background)",
                      confidence=max(v["confidence"] for v in fingers.values()))
    elif len(seen) == 2 and abs(fingers["A"]["gap_mm"] - fingers["B"]["gap_mm"]) > MAX_FINGER_DISAGREEMENT_MM:
        a, b = fingers["A"]["gap_mm"], fingers["B"]["gap_mm"]
        confidence = min(fingers["A"]["confidence"], fingers["B"]["confidence"])
        if confidence >= ASYMMETRIC_CONFIDENCE:
            result.update(status="asymmetric", reason="the two fingers are at different displacements",
                          asymmetric_gap_mm=round((a + b) / 2.0, 2), off_centre_mm=round((a - b) / 4.0, 1),
                          confidence=confidence)
        else:
            result.update(status="unknown", reason="the two fingers disagree", confidence=confidence)
    else:
        result.update(gap_mm=round(float(np.mean([fingers[f]["gap_mm"] for f in seen])), 2),
                      confidence=min(fingers[f]["confidence"] for f in seen))
    return result


def possession(measured: dict, commanded_gap_mm: float) -> dict:
    """``{'possession': 'holding'|'empty'|'unknown', 'basis': text}`` from a measurement and the commanded gap.

    Conservative: never ``holding`` without a squeeze. holding: the fingers stopped wider than commanded, so
    something between them is squeezed; on an asymmetric hand, each finger on its own stopped wider than commanded.
    empty: the fingers are closed (nothing thicker than the tolerance between them) or the hand is open or opening.
    unknown: no measurement, or the fingers rest at an intermediate commanded width, where nothing is squeezed and
    the gap cannot tell whether an object sits loosely between them, or an asymmetric hand whose fingers did not
    both stop wider than commanded (one of them is pushed by a contact, still moving, or misread).
    """
    if measured.get("status") == "asymmetric":
        a, b = (measured["fingers"][f]["gap_mm"] for f in ("A", "B"))
        commanded = max(float(commanded_gap_mm), EMPTY_STOP_MM)
        if min(a, b) > commanded + GAP_TOLERANCE_MM:
            width, off = measured["asymmetric_gap_mm"], measured["off_centre_mm"]
            return {"possession": "holding",
                    "basis": f"fingers stopped at different displacements (readings {a:.1f} and {b:.1f} mm), commanded "
                             f"{commanded:.1f} mm: squeezing something about {width:.0f} mm wide that sits about "
                             f"{abs(off):.0f} mm off the hand's centre line, toward {'p1' if off > 0 else 'p0'} of "
                             "gripper_pose_points"}
        return {"possession": "unknown",
                "basis": f"the two fingers read different displacements ({a:.1f} and {b:.1f} mm) and did not both stop "
                         f"wider than the commanded {commanded:.1f} mm: one of them is pushed by a contact, still "
                         "moving, or misread"}
    gap = measured.get("gap_mm")
    if measured.get("status") != "measured" or gap is None:
        return {"possession": "unknown", "basis": measured.get("reason", "gap unknown")}
    commanded = max(float(commanded_gap_mm), EMPTY_STOP_MM)
    if gap > commanded + GAP_TOLERANCE_MM:
        return {"possession": "holding",
                "basis": f"fingers stopped at {gap:.1f} mm, commanded {commanded:.1f} mm: squeezing something about "
                         f"{gap:.0f} mm wide"}
    if gap < commanded - GAP_TOLERANCE_MM:
        opening = commanded >= OPEN_GAP_MM - GAP_TOLERANCE_MM
        return {"possession": "empty" if opening else "unknown",
                "basis": f"fingers at {gap:.1f} mm, still opening toward the commanded {commanded:.1f} mm"}
    if commanded >= OPEN_GAP_MM - GAP_TOLERANCE_MM:
        return {"possession": "empty", "basis": f"hand open (fingers at {gap:.1f} mm)"}
    if gap <= EMPTY_STOP_MM + GAP_TOLERANCE_MM:
        return {"possession": "empty",
                "basis": f"fingers at {gap:.2f} mm, closed on nothing (nothing thicker than about "
                         f"{GAP_TOLERANCE_MM:.1f} mm between them; a thinner thing, such as a blade or "
                         "a sheet, reads the same as nothing: the wrist image tells them apart)"}
    return {"possession": "unknown",
            "basis": f"fingers at the commanded {commanded:.0f} mm: nothing squeezed; an object up to about "
                     f"{commanded + GAP_TOLERANCE_MM:.0f} mm could sit loosely between them"}


#: How the planner should read the measured fields (observation state and gripper-event feedback).
GAP_SEMANTICS = ("measured_gap_mm is the finger gap measured from this arm's wrist image (the robot's own finger "
                 "geometry against the image); possession is holding (fingers stopped wider than commanded: "
                 "something is squeezed), empty (fingers closed on nothing, or the hand open; a thing thinner than "
                 "about 1.5 mm reads as empty, so check the wrist image before concluding that a thin thing was "
                 "missed or lost) or unknown (fingers not visible, or resting at the commanded width with nothing "
                 "squeezed); off_centre_mm, when present, is how far the squeezed thing sits from the hand's centre "
                 "line along the jaw direction (positive toward p1 of gripper_pose_points); gap_at_grasp_mm and "
                 "gap_change_since_grasp_mm compare the gap with the one measured when this hand closed on the "
                 "thing (fingers closing in mean it is slipping or turning in the grip); commanded_* fields only "
                 "echo the command")


def arm_state(image, commanded_gap_mm: float, gap_at_grasp_mm: float | None = None) -> dict:
    """The measured fields of one arm for the observation state and the gripper-event feedback.

    ``gap_at_grasp_mm`` is the gap measured when this hand closed on what it holds (None: not known, or nothing
    held since); while the hand still measures holding, the change since then is reported, and named as slipping
    when the fingers have closed in by SLIP_NOTE_MM or more.
    """
    m = measure(image) if image is not None else {"status": "unknown", "gap_mm": None, "confidence": 0.0,
                                                    "reason": "no wrist image"}
    p = possession(m, commanded_gap_mm)
    gap = m["gap_mm"]
    state = {}
    if m.get("status") == "asymmetric" and p["possession"] == "holding":
        gap = m["asymmetric_gap_mm"]
        state["off_centre_mm"] = m["off_centre_mm"]
    commanded = max(float(commanded_gap_mm), EMPTY_STOP_MM)
    basis = p["basis"]
    if gap_at_grasp_mm is not None and p["possession"] == "holding" and gap is not None:
        change = round(float(gap) - float(gap_at_grasp_mm), 1)
        state.update(gap_at_grasp_mm=round(float(gap_at_grasp_mm), 2), gap_change_since_grasp_mm=change)
        if change <= -SLIP_NOTE_MM:
            basis += (f"; the fingers have closed in by {-change:.1f} mm since the grasp ({gap_at_grasp_mm:.1f} mm): "
                      "the thing is slipping or turning in the grip")
    return {"measured_gap_mm": gap, "gap_confidence": m.get("confidence", 0.0),
            "fingers_at_command": None if gap is None else bool(abs(gap - commanded) <= GAP_TOLERANCE_MM),
            "possession": p["possession"], "possession_basis": basis, **state}


#: How the planner should read the measured fields when they come from the gripper's own finger reading.
READING_SEMANTICS = ("measured_gap_mm is the gap between the pads computed from the gripper's own measured finger "
                     "position (a noisy reading, the median of the last few control steps); possession is holding "
                     "(commanded closed and the fingers stopped at least {holding:.0f} mm apart: something is squeezed), "
                     "empty (commanded closed and the fingers at most {empty:.0f} mm apart, or the hand open; a thing "
                     "thinner than about {empty:.0f} mm reads as empty, so check the wrist image before concluding that "
                     "a thin thing was missed or lost) or unknown (between those gaps); gap_at_grasp_mm and "
                     "gap_change_since_grasp_mm compare the gap with the one measured when this hand closed on the "
                     "thing; commanded_* fields only echo the command")


def reading_state(gap_mm, commanded_gap_mm: float, gap_at_grasp_mm: float | None, *, empty_mm: float, holding_mm: float,
                  slip_mm: float, source: str = "the gripper's measured finger reading") -> dict:
    """The measured fields of one arm whose gap comes from the gripper's own finger reading (a gripper that only
    opens or closes; see innerloop.base.body.GripperReading). Same fields as :func:`arm_state`."""
    if gap_mm is None:
        return not_measured(f"no finger reading yet ({source})")
    gap = round(float(gap_mm), 1)
    commanded = float(commanded_gap_mm)
    state = {"measured_gap_mm": gap, "gap_confidence": 1.0, "empty_limit_mm": float(empty_mm)}
    if commanded >= OPEN_GAP_MM / 2:  # the hand is commanded open
        return {**state, "fingers_at_command": bool(gap >= holding_mm), "possession": "empty",
                "possession_basis": f"hand open (fingers {gap:.0f} mm apart, from {source})"}
    if gap >= holding_mm:
        basis = (f"fingers stopped {gap:.0f} mm apart while commanded closed (from {source}): squeezing something about "
                 f"{gap:.0f} mm wide")
        if gap_at_grasp_mm is not None:
            change = round(gap - float(gap_at_grasp_mm), 1)
            state.update(gap_at_grasp_mm=round(float(gap_at_grasp_mm), 1), gap_change_since_grasp_mm=change)
            if change <= -slip_mm:
                basis += (f"; the fingers have closed in by {-change:.0f} mm since the grasp ({gap_at_grasp_mm:.0f} mm): "
                          "the thing is slipping or turning in the grip")
        return {**state, "fingers_at_command": False, "possession": "holding", "possession_basis": basis}
    if gap <= empty_mm:
        return {**state, "fingers_at_command": True, "possession": "empty",
                "possession_basis": (f"fingers {gap:.0f} mm apart, closed on nothing (from {source}; a thing thinner "
                                     f"than about {empty_mm:.0f} mm reads the same: the wrist image tells them apart)")}
    return {**state, "fingers_at_command": False, "possession": "unknown",
            "possession_basis": (f"fingers {gap:.0f} mm apart while commanded closed (from {source}): between "
                                 f"{empty_mm:.0f} and {holding_mm:.0f} mm the reading cannot tell a thin thing from "
                                 "nothing; check the wrist image")}


def not_measured(reason: str) -> dict:
    """The measured fields of an arm whose gap cannot be measured on this platform (no silhouette table for its
    wrist camera): nothing measured, possession unknown, and why."""
    return {"measured_gap_mm": None, "gap_confidence": 0.0, "fingers_at_command": None, "possession": "unknown",
            "possession_basis": str(reason)}


def event_text(starts: float, goal: float, commanded_gap_mm: float, state: dict) -> str:
    """One line for a gripper event, measured after its settle steps: e.g. 'closed on an object at 47 mm'."""
    gap, poss = state.get("measured_gap_mm"), state.get("possession")
    if gap is None:
        return "gap not measured: " + str(state.get("possession_basis"))
    if goal < starts:  # narrowing
        if poss == "holding":
            off = state.get("off_centre_mm")
            return f"closed on an object at {gap:.0f} mm" + ("" if off is None else f", {abs(off):.0f} mm off-centre")
        if poss == "empty":
            limit = float(state.get("empty_limit_mm") or GAP_TOLERANCE_MM)
            return f"closed empty (fingers at {gap:.1f} mm; a thing thinner than {limit:.1f} mm reads the same)"
        if state.get("fingers_at_command"):
            return f"reached the commanded {commanded_gap_mm:.0f} mm; nothing squeezed"
        return f"fingers at {gap:.0f} mm, commanded {commanded_gap_mm:.0f} mm"
    if state.get("fingers_at_command"):
        return f"opened to {gap:.0f} mm"
    if gap < commanded_gap_mm:
        return f"still opening: fingers at {gap:.0f} mm of the commanded {commanded_gap_mm:.0f} mm"
    return f"fingers at {gap:.0f} mm, commanded {commanded_gap_mm:.0f} mm (blocked wider than commanded)"


# ----------------------------------------------------------------------------------------------- offline renderer

#: Finger joint origins in link6 (X5A.urdf joint7 / joint8) and their slide directions.
FINGER_JOINTS = {"link7": (np.array([0.08657, 0.024896, -0.0002436]), np.array([0.0, 1.0, 0.0])),
                 "link8": (np.array([0.08657, -0.0249, -0.00024366]), np.array([0.0, -1.0, 0.0]))}
#: Finger joint value at gap 0: each finger face sits 0.4 mm from the joint zero.
FACE_OFFSET_M = 0.0004


def _stl(path: Path) -> np.ndarray:
    data = Path(path).read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84:84 + n * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return rec["v"].reshape(n, 3, 3).astype(np.float64)


def render_silhouettes(gap_mm: float, mesh_dir: Path, width: int = 640, height: int = 480) -> dict:
    """Boolean masks of both fingers in a wrist image at ``gap_mm``, from the meshes and the wrist calibration."""
    from PIL import Image, ImageDraw

    from .calibration import WRIST_K, WRIST_MOUNT

    q = gap_mm / 2000.0 - FACE_OFFSET_M
    link6_to_camera = np.linalg.inv(WRIST_MOUNT)
    masks = {}
    for name, (origin, axis) in FINGER_JOINTS.items():
        pts = (_stl(Path(mesh_dir) / f"{name}.STL") + origin + q * axis).reshape(-1, 3)
        cam = pts @ link6_to_camera[:3, :3].T + link6_to_camera[:3, 3]
        optical = cam * np.array([1.0, -1.0, -1.0])  # OpenGL camera axes -> optical (x right, y down, z forward)
        z = optical[:, 2]
        uv = (optical @ WRIST_K.T)[:, :2] / np.maximum(z[:, None], 1e-6)
        ok = (z.reshape(-1, 3) > 1e-4).all(axis=1)
        canvas = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(canvas)
        for tri in uv.reshape(-1, 3, 2)[ok]:
            draw.polygon([tuple(p) for p in tri], fill=255)
        masks[name] = np.asarray(canvas) > 0
    return masks


def render_silhouette_table(mesh_dir: Path, out: Path = TABLE, step_mm: float = 0.5) -> dict:
    """Write the per-gap, per-row finger intervals (image-left finger 'a', image-right 'b'; -1 = not in the row)."""
    gaps = np.round(np.arange(EMPTY_STOP_MM, OPEN_GAP_MM + 1e-9, step_mm), 3)
    masks = [render_silhouettes(float(g), mesh_dir) for g in gaps]
    any_row = np.zeros(masks[0]["link7"].shape[0], bool)
    for m in masks:
        any_row |= m["link7"].any(axis=1) | m["link8"].any(axis=1)
    rows = np.flatnonzero(any_row)
    a = -np.ones((len(gaps), len(rows), 2), np.int16)
    b = -np.ones((len(gaps), len(rows), 2), np.int16)
    for i, m in enumerate(masks):
        left, right = sorted(m, key=lambda k: np.flatnonzero(m[k].any(axis=0)).mean())
        for arr, mask in ((a, m[left]), (b, m[right])):
            for j, r in enumerate(rows):
                cols = np.flatnonzero(mask[r])
                if cols.size:
                    arr[i, j] = (cols.min(), cols.max())
    np.savez_compressed(out, gaps_mm=gaps, rows=rows.astype(np.int16), a=a, b=b)
    table.cache_clear()
    return {"gaps": len(gaps), "rows": len(rows), "path": str(out)}
