"""Versioned 3D Scene-Element Table #N (strictly non-privileged RGB-D + SAM3).

Analogous to Freefall's Accessibility Element Table (`#1`, `#2`, ...), but grounded
in 3D robot world coordinates via calibrated camera intrinsics/extrinsics and SAM3
segmentation masks. Maintains persistent object IDs (`o<id>:<incarnation>`), bumps
incarnation when an object shifts beyond `incarnation_shift_m` or changes attachment,
and supports just-in-time (JIT) pose re-binding at physical dispatch time.
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import urllib.request
import zlib
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..types import SceneElement, SceneSnapshot


def render_som_overlay(png_bytes: bytes, snapshot: SceneSnapshot) -> bytes:
    """Draw non-privileged SAM3 Set-of-Mark (`o1`, `o2`, ...) tags onto agentview PNG."""
    if not snapshot.elements:
        return png_bytes
    with Image.open(io.BytesIO(png_bytes)) as im:
        out = im.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    for el in sorted(snapshot.elements.values(), key=lambda e: e.obj_id):
        if el.mask_bbox_px is None or el.attached or not el.visible:
            continue
        x1, y1, x2, y2 = el.mask_bbox_px
        cx = max(12, min(w - 22, (x1 + x2) // 2))
        # Place badge just ABOVE the object bbox so front textures/labels (cans, boxes) remain visible
        by1 = max(2, y1 - 13) if y1 >= 14 else min(h - 15, y2 + 2)
        bx1, bx2, by2 = cx - 9, cx + 13, by1 + 12
        tag = f"o{el.obj_id}"
        draw.rectangle((bx1, by1, bx2, by2), fill=(15, 15, 15), outline=(255, 220, 40), width=1)
        draw.text((bx1 + 2, by1 + 1), tag, fill=(255, 235, 80))
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def _backoff_phrases(phrase: str) -> list[str]:
    """Generate semantically ordered open-vocab fallbacks for multi-word queries."""
    clean = re.sub(r"\s+", " ", phrase.strip())
    words = clean.split()
    low = clean.lower()
    toks = set(re.findall(r"[a-z]+", low))
    out: list[str] = [clean]

    # Semantic container fallbacks BEFORE blind head-noun truncation so e.g.
    # 'tomato sauce' tries 'tomato sauce can' -> 'can' before matching a 'sauce' bottle,
    # and 'salad dressing' / 'ketchup' try '<phrase> bottle' -> 'bottle' instead of 'can'.
    if "moka" in toks or "espresso" in toks:
        out.extend(["coffee pot", "pot"])
    elif any(k in toks for k in ("ketchup", "dressing", "bbq", "wine")):
        if "bottle" not in toks:
            out.append(f"{clean} bottle")
        out.append("bottle")
    elif "soup" in toks or ("tomato" in toks and "sauce" in toks):
        if "can" not in toks:
            out.append(f"{clean} can")
        out.append("can")
    elif any(k in toks for k in ("cheese", "butter", "pudding", "cookie")):
        if "box" not in toks:
            out.append(f"{clean} box")
        out.extend(["box", "carton"])
    elif any(k in toks for k in ("milk", "juice")):
        out.extend(["carton", "bottle", "box"])
    else:
        if len(words) >= 3:
            out.append(" ".join(words[-2:]))
        if len(words) >= 2:
            out.append(words[-1])
        if "can" in toks:
            out.append("can")
        elif "bottle" in toks:
            out.append("bottle")
        elif "box" in toks:
            out.extend(["box", "carton"])
        elif "sauce" in toks:
            out.extend(["bottle", "can"])
        elif "drawer" in toks:
            out.append("cabinet")
    return list(dict.fromkeys(w for w in out if w))


_SPATIAL_STOP = frozenset({"top", "bottom", "front", "back", "side", "center", "middle", "left", "right", "layer", "top layer", "middle layer", "bottom layer"})


def _singularize_plural_head(phrase: str) -> str:
    words = phrase.split()
    if not words:
        return phrase
    last = words[-1]
    if len(last) > 3 and last.endswith("boxes"):
        words[-1] = last[:-2]
    elif len(last) > 3 and last.endswith("s") and not last.endswith(("ss", "us", "is", "es")):
        words[-1] = last[:-1]
    return " ".join(words)


def extract_noun_phrases(language: str) -> list[str]:
    """Generic English noun-phrase extraction strictly from the public task language."""
    parts = re.split(
        r"\b(?:and|or|in|on|at|of|under|above|below|between|into|from|to|with|not|behind|next|near|for|before|after)\b|[.,;]",
        language.lower(),
    )
    cleaned: list[str] = []
    for part in parts:
        m = re.search(r"\b(a|an|the|both)\s+(.+)", part)
        if not m:
            continue
        det, val = m.group(1), re.sub(r"\s+", " ", m.group(2)).strip()
        if det == "both":
            val = re.sub(r"^(?:a|an|the)\s+", "", val).strip()
            val = _singularize_plural_head(val)
        if val and val not in _SPATIAL_STOP:
            cleaned.append(val)
    return list(dict.fromkeys(cleaned)) or [language.strip()]


def _decode_sam3_mask(mask_b64: str, shape: tuple[int, int]) -> np.ndarray:
    raw = base64.b64decode(mask_b64)
    try:
        raw = zlib.decompress(raw)
    except Exception:
        pass
    h, w = int(shape[0]), int(shape[1])
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size == h * w:
        return arr.reshape((h, w)) > 0
    try:
        im = Image.open(io.BytesIO(raw)).convert("L")
        return np.asarray(im) > 0
    except Exception:
        return np.zeros((h, w), dtype=bool)


def query_sam3_http(
    sam3_url: str,
    rgb_img: Image.Image,
    text_prompt: str,
    timeout_s: float = 20.0,
) -> list[dict[str, Any]]:
    buf = io.BytesIO()
    rgb_img.save(buf, format="PNG", compress_level=1)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    url = sam3_url.rstrip("/")
    if not url.endswith("/segment"):
        url = f"{url}/segment"
    req = urllib.request.Request(
        url,
        data=json.dumps({"image_base64": b64, "text_prompt": text_prompt}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return list(data.get("results", []))


def backproject_mask_robosuite(
    sim: Any,
    camera_name: str,
    depth_flipped: np.ndarray,
    mask: np.ndarray,
    *,
    real_depth: np.ndarray | None = None,
    K: np.ndarray | None = None,
    T_world_cam: np.ndarray | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[int, int, int, int]] | None:
    """Backproject boolean mask to 3D world (center, lo5, hi95, rim, mask_bbox_px)."""
    CU = None
    if real_depth is None or K is None or T_world_cam is None:
        from robosuite.utils import camera_utils as CU

    h, w = depth_flipped.shape[:2]
    if real_depth is None:
        real_depth = CU.get_real_depth_map(sim, depth_flipped)
        if real_depth.ndim == 3:
            real_depth = real_depth[:, :, 0]
    ys, xs = np.nonzero(mask)
    if xs.size < 4:
        return None
    zs = real_depth[ys, xs]
    valid = np.isfinite(zs) & (zs > 0.05) & (zs < 4.0)
    if int(valid.sum()) < 4:
        return None
    xs, ys, zs = xs[valid], ys[valid], zs[valid]
    bbox_px = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    if K is None:
        K = CU.get_camera_intrinsic_matrix(sim, camera_name, h, w)
    if T_world_cam is None:
        T_world_cam = CU.get_camera_extrinsic_matrix(sim, camera_name)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    xc = (xs - cx) * zs / fx
    yc = (ys - cy) * zs / fy
    pts_cam = np.stack([xc, yc, zs, np.ones_like(zs)], axis=1)
    pts_world = (T_world_cam @ pts_cam.T).T[:, :3]

    med = np.median(pts_world, axis=0)
    lo = np.percentile(pts_world, 5, axis=0)
    hi = np.percentile(pts_world, 95, axis=0)
    # Camera-unbiased XY center: 3D bbox midpoint avoids near-side surface sampling bias of raw median
    center = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), float(med[2])], dtype=float)
    # Robust top rim band relative to hi[2] (works for both shallow plates and tall mugs without excluding high rims)
    z_hi = float(hi[2])
    z_p85 = float(np.percentile(pts_world[:, 2], 85))
    top_mask = (
        (pts_world[:, 2] >= z_p85)
        & (pts_world[:, 2] <= z_hi + 0.015)
        & (np.linalg.norm(pts_world[:, :2] - center[:2], axis=1) <= 0.095)
    )
    top_pts = pts_world[top_mask] if top_mask.any() else pts_world
    dists = np.linalg.norm(top_pts[:, :2] - center[:2], axis=1)
    # Use 95th-percentile radial point to reject isolated 1-pixel mask outliers
    order = np.argsort(dists)
    rim_idx = int(order[min(len(order) - 1, int(0.95 * (len(order) - 1)))]) if len(order) >= 4 else int(order[-1])
    rim = top_pts[rim_idx]

    def _t3(v: np.ndarray) -> tuple[float, float, float]:
        return (round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4))

    return _t3(center), _t3(lo), _t3(hi), _t3(rim), bbox_px


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


class SceneTableManager:
    """Maintains persistent versioned 3D object entries `o<id>:<incarnation>`."""

    def __init__(
        self,
        *,
        match_radius_m: float = 0.14,
        incarnation_shift_m: float = 0.06,
    ) -> None:
        self.match_radius_m = match_radius_m
        self.incarnation_shift_m = incarnation_shift_m
        self._next_obj_id = 1
        self._snapshot_id = 0
        self._by_id: dict[int, SceneElement] = {}
        self.latest_snapshot = SceneSnapshot(snapshot_id=0, frame_seq=0, t=0.0, elements={})

    def current(self) -> SceneSnapshot:
        return self.latest_snapshot

    def rois(self) -> list[tuple[int, int, int, int]]:
        return [el.mask_bbox_px for el in self._by_id.values() if el.mask_bbox_px is not None and el.visible]

    def update_detections(
        self,
        detections: list[dict[str, Any]],
        *,
        frame_seq: int,
        t: float,
    ) -> tuple[SceneSnapshot, list[tuple[str, float]]]:
        """Match detections to persistent IDs, bump incarnations on large shifts.

        Returns (new_snapshot, shifts) where shifts is a list of (ref, displacement_m).
        """
        shifts: list[tuple[str, float]] = []
        matched_ids: set[int] = set()

        for det in detections:
            label = str(det["label"]).strip()
            center = tuple(float(v) for v in det["center_xyz"])
            rim = tuple(float(v) for v in det.get("rim_xyz", center))
            bmin = tuple(float(v) for v in det.get("bbox_min", center))
            bmax = tuple(float(v) for v in det.get("bbox_max", center))
            score = float(det.get("score", 0.5))
            bbox_px = det.get("mask_bbox_px")
            provenance = str(det.get("provenance", "measured"))
            raw_aff = det.get("affordances")
            affordances = tuple(str(a) for a in raw_aff) if raw_aff else ("pregrasp", "grasp", "preplace", "support")
            is_patch = provenance == "rgbd_support_patch"

            # Same-batch spatial dedup: if a higher-confidence detection ALREADY claimed
            # this 3D location (within 4.5cm XY AND 3.2cm Z — preserving vertically stacked objects),
            # drop this duplicate/conflicting label. Support patches never collide with physical tracks.
            if any(
                (self._by_id[m].provenance == "rgbd_support_patch") == is_patch
                and math.hypot(self._by_id[m].center_xyz[0] - center[0], self._by_id[m].center_xyz[1] - center[1]) <= 0.045
                and abs(self._by_id[m].center_xyz[2] - center[2]) < 0.032
                for m in matched_ids
            ):
                continue

            # Match by same label within match_radius_m, OR cross-label spatial dedup at same height
            best_id: int | None = None
            best_d = self.match_radius_m
            cross_label_hit = False
            for oid, prev in self._by_id.items():
                if oid in matched_ids:
                    continue
                # Isolate tabletop support patches from physical-object association & cross-label dedup
                if (prev.provenance == "rgbd_support_patch") != is_patch:
                    continue
                d = _dist3(prev.center_xyz, center)
                xy_d = math.hypot(prev.center_xyz[0] - center[0], prev.center_xyz[1] - center[1])
                dz = abs(prev.center_xyz[2] - center[2])
                if prev.label.lower() == label.lower() and d <= best_d:
                    best_d = d
                    best_id = oid
                    cross_label_hit = False
                elif (not is_patch) and xy_d <= 0.045 and dz < 0.032 and (best_id is None or d < best_d):
                    best_d = d
                    best_id = oid
                    cross_label_hit = True

            if best_id is None:
                oid = self._next_obj_id
                self._next_obj_id += 1
                el = SceneElement(
                    obj_id=oid,
                    incarnation=1,
                    label=label,
                    center_xyz=center,
                    rim_xyz=rim,
                    bbox_min=bmin,
                    bbox_max=bmax,
                    score=score,
                    measured_t=t,
                    snapshot_seq=frame_seq,
                    affordances=affordances,
                    mask_bbox_px=bbox_px,
                    provenance=provenance,
                )
                self._by_id[oid] = el
                matched_ids.add(oid)
            else:
                prev = self._by_id[best_id]
                d = _dist3(prev.center_xyz, center)
                # For cross-label overlap at same 3D spot, keep the higher-confidence semantic label
                keep_label = label if (not cross_label_hit or score > prev.score + 0.05) else prev.label
                keep_score = max(score, prev.score) if cross_label_hit else score
                inc = prev.incarnation + 1 if d > self.incarnation_shift_m else prev.incarnation
                el = SceneElement(
                    obj_id=best_id,
                    incarnation=inc,
                    label=keep_label,
                    center_xyz=center,
                    rim_xyz=rim,
                    bbox_min=bmin,
                    bbox_max=bmax,
                    score=keep_score,
                    measured_t=t,
                    snapshot_seq=frame_seq,
                    affordances=prev.affordances,
                    attached=prev.attached,
                    visible=True,
                    mask_bbox_px=bbox_px or prev.mask_bbox_px,
                    provenance=provenance,
                )
                self._by_id[best_id] = el
                matched_ids.add(best_id)
                if d > 0.005:
                    shifts.append((el.ref, d))

        self._snapshot_id += 1
        snap = SceneSnapshot(
            snapshot_id=self._snapshot_id,
            frame_seq=frame_seq,
            t=t,
            elements={el.ref: el for el in self._by_id.values()},
        )
        self.latest_snapshot = snap
        return snap, shifts

    def set_attached_ids(self, obj_ids: set[int], *, frame_seq: int, t: float) -> SceneSnapshot:
        """Update expected attachment state for one or more held objects (dual-arm support)."""
        for oid, el in list(self._by_id.items()):
            want = oid in obj_ids
            if el.attached != want:
                self._by_id[oid] = SceneElement(
                    obj_id=el.obj_id,
                    incarnation=el.incarnation,
                    label=el.label,
                    center_xyz=el.center_xyz,
                    rim_xyz=el.rim_xyz,
                    bbox_min=el.bbox_min,
                    bbox_max=el.bbox_max,
                    score=el.score,
                    measured_t=t,
                    snapshot_seq=frame_seq,
                    affordances=el.affordances,
                    attached=want,
                    visible=el.visible,
                    mask_bbox_px=el.mask_bbox_px,
                    provenance=el.provenance,
                )
        self._snapshot_id += 1
        snap = SceneSnapshot(
            snapshot_id=self._snapshot_id,
            frame_seq=frame_seq,
            t=t,
            elements={el.ref: el for el in self._by_id.values()},
        )
        self.latest_snapshot = snap
        return snap

    def set_attached(self, obj_id: int | None, *, frame_seq: int, t: float) -> SceneSnapshot:
        """Update expected attachment state from a physical execution receipt."""
        return self.set_attached_ids({obj_id} if obj_id is not None else set(), frame_seq=frame_seq, t=t)

    def apply_calibration_update(
        self,
        obj_id: int,
        det: dict[str, Any],
        *,
        frame_seq: int,
        t: float,
        provenance: str = "stereo_verified",
    ) -> SceneSnapshot | None:
        """Update a stationary tracked object in-place by exact obj_id WITHOUT bumping incarnation."""
        prev = self._by_id.get(obj_id)
        if prev is None:
            return None
        center = tuple(float(v) for v in det["center_xyz"])
        rim = tuple(float(v) for v in det.get("rim_xyz", center))
        bmin = tuple(float(v) for v in det.get("bbox_min", prev.bbox_min))
        bmax = tuple(float(v) for v in det.get("bbox_max", prev.bbox_max))
        self._by_id[obj_id] = SceneElement(
            obj_id=prev.obj_id,
            incarnation=prev.incarnation,
            label=prev.label,
            center_xyz=center,
            rim_xyz=rim,
            bbox_min=bmin,
            bbox_max=bmax,
            score=max(prev.score, float(det.get("score", prev.score))),
            measured_t=t,
            snapshot_seq=frame_seq,
            affordances=prev.affordances,
            attached=prev.attached,
            visible=True,
            mask_bbox_px=det.get("mask_bbox_px") or prev.mask_bbox_px,
            provenance=provenance,
        )
        self._snapshot_id += 1
        snap = SceneSnapshot(
            snapshot_id=self._snapshot_id,
            frame_seq=frame_seq,
            t=t,
            elements={el.ref: el for el in self._by_id.values()},
        )
        self.latest_snapshot = snap
        return snap

    def update_element_in_place(
        self,
        obj_id: int,
        new_el: SceneElement,
        *,
        frame_seq: int,
        t: float,
    ) -> SceneSnapshot:
        """Replace a tracked SceneElement by exact obj_id and advance snapshot cleanly."""
        self._by_id[obj_id] = new_el
        self._snapshot_id += 1
        snap = SceneSnapshot(
            snapshot_id=self._snapshot_id,
            frame_seq=frame_seq,
            t=t,
            elements={el.ref: el for el in self._by_id.values()},
        )
        self.latest_snapshot = snap
        return snap

    def retire_object(self, obj_id: int | None, *, frame_seq: int, t: float) -> SceneSnapshot:
        """Retire a moved/released object's stale pre-pick pose until freshly re-observed."""
        if obj_id is not None and obj_id in self._by_id:
            del self._by_id[obj_id]
        self._snapshot_id += 1
        snap = SceneSnapshot(
            snapshot_id=self._snapshot_id,
            frame_seq=frame_seq,
            t=t,
            elements={el.ref: el for el in self._by_id.values()},
        )
        self.latest_snapshot = snap
        return snap

    def scan_robosuite_sam3(
        self,
        *,
        sim: Any,
        sam3_url: str,
        prompts: list[str],
        frame_seq: int,
        t: float,
        camera_name: str = "agentview",
        img_size: int = 256,
        max_instances: int = 5,
        perception_bounds: tuple[float, float, float, float, float, float] = (-0.70, 0.70, -0.70, 0.70, -0.10, 1.60),
    ) -> tuple[SceneSnapshot, list[tuple[str, float]]]:
        """Run non-privileged SAM3 + RGB-D backprojection and refresh the Scene Table."""
        from robosuite.utils import camera_utils as CU

        rgb_raw, depth_raw = sim.render(
            width=img_size, height=img_size, camera_name=camera_name, depth=True
        )
        rgb_img = Image.fromarray(np.flipud(rgb_raw).copy())
        depth_img = np.flipud(depth_raw).copy()
        real_depth = CU.get_real_depth_map(sim, depth_img)
        if real_depth.ndim == 3:
            real_depth = real_depth[:, :, 0]
        h, w = depth_img.shape[:2]
        K = CU.get_camera_intrinsic_matrix(sim, camera_name, h, w)
        T_world_cam = CU.get_camera_extrinsic_matrix(sim, camera_name)
        xmin, xmax, ymin, ymax, zmin, zmax = perception_bounds

        detections: list[dict[str, Any]] = []
        for prompt in prompts:
            chosen_dets: list[dict[str, Any]] = []
            for cand in _backoff_phrases(prompt):
                preds = query_sam3_http(sam3_url, rgb_img, cand)
                if not preds:
                    continue
                # Backproject and filter out-of-workspace background detections BEFORE confidence/cap!
                in_ws: list[dict[str, Any]] = []
                for pred in preds:
                    mask = _decode_sam3_mask(pred["mask_base64"], tuple(pred["shape"]))
                    bp = backproject_mask_robosuite(
                        sim,
                        camera_name,
                        depth_img,
                        mask,
                        real_depth=real_depth,
                        K=K,
                        T_world_cam=T_world_cam,
                    )
                    if bp is None:
                        continue
                    med, lo, hi, rim, bbox_px = bp
                    if not (xmin <= med[0] <= xmax and ymin <= med[1] <= ymax and zmin <= med[2] <= zmax):
                        continue
                    in_ws.append(
                        {
                            "label": cand,
                            "score": float(pred.get("score", 0.0)),
                            "center_xyz": med,
                            "rim_xyz": rim,
                            "bbox_min": lo,
                            "bbox_max": hi,
                            "mask_bbox_px": bbox_px,
                        }
                    )
                if not in_ws:
                    continue
                in_ws.sort(key=lambda d: d["score"], reverse=True)
                # Deduplicate duplicate masks of the same physical object before SNR/confidence check
                deduped: list[dict[str, Any]] = []
                for det in in_ws:
                    c = det["center_xyz"]
                    if any(
                        math.hypot(k["center_xyz"][0] - c[0], k["center_xyz"][1] - c[1]) <= 0.045
                        and abs(k["center_xyz"][2] - c[2]) < 0.032
                        for k in deduped
                    ):
                        continue
                    deduped.append(det)
                if not deduped:
                    continue
                top_s = deduped[0]["score"]
                if top_s >= 0.28:
                    # Standard relative-confidence filter: keeps genuine multi-instance objects
                    # while rejecting weak false positives.
                    rel_floor = max(0.32, 0.65 * top_s) if top_s >= 0.45 else 0.28
                    vp = [d for d in deduped if d["score"] >= rel_floor][:max_instances]
                elif top_s >= 0.24 and (len(deduped) == 1 or top_s >= 2.0 * deduped[1]["score"]):
                    # Isolated high-SNR peak (e.g. 0.26 vs 0.05 background): explicitly admit the peak
                    vp = [deduped[0]]
                else:
                    vp = []
                if vp:
                    chosen_dets = vp
                    break
            detections.extend(chosen_dets)
        # Sort high-confidence detections first so strong semantic labels win spatial dedup
        detections.sort(key=lambda d: d["score"], reverse=True)
        return self.update_detections(detections, frame_seq=frame_seq, t=t)
