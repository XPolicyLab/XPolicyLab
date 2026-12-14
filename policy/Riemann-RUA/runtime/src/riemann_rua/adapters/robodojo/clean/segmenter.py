"""Pure-RGB task-agnostic colorimetric and foreground-contrast segmenter."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from riemann_rua.robot.control.rig import TABLE_X, TABLE_Y, TABLE_Z


class SegmentationError(RuntimeError):
    """Local segmentation failed or refused a request."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class SegmentationUnavailable(SegmentationError):
    """Local segmentation is unavailable."""


@dataclass(eq=False)
class Segment:
    mask: np.ndarray  # bool, H x W
    score: float
    box: tuple[int, int, int, int]  # x0, y0, x1, y1, inclusive pixels
    area: int = 0  # pixels in the mask

    @property
    def center(self) -> tuple[float, float]:
        """Mean (x, y) of the mask's pixels."""
        ys, xs = np.nonzero(self.mask)
        return float(xs.mean()), float(ys.mean())


def image_id(rgb: np.ndarray) -> str:
    """Deterministic SHA-256 digest of an H x W x 3 uint8 RGB picture."""
    h, w = rgb.shape[:2]
    digest = hashlib.sha256(b"%dx%d:" % (h, w))
    digest.update(memoryview(np.ascontiguousarray(rgb)).cast("B"))
    return digest.hexdigest()


def _box_of(pixels: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(pixels)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


COLOR_ALIASES: dict[str, str] = {
    "red": "red", "crimson": "red", "scarlet": "red", "maroon": "red", "burgundy": "red",
    "turquoise": "turquoise", "cyan": "turquoise", "teal": "turquoise", "aqua": "turquoise", "mint": "turquoise",
    "violet": "violet", "purple": "violet", "magenta": "violet", "lavender": "violet", "lilac": "violet", "plum": "violet",
    "blue": "blue", "navy": "blue", "azure": "blue", "cobalt": "blue", "indigo": "blue",
    "green": "green", "lime": "green", "olive": "green", "emerald": "green",
    "yellow": "yellow", "gold": "yellow", "amber": "yellow", "mustard": "yellow", "lemon": "yellow",
    "orange": "orange", "coral": "orange", "peach": "orange", "tangerine": "orange",
    "pink": "pink", "rose": "pink", "salmon": "pink",
    "white": "white", "ivory": "white", "cream": "white",
    "black": "black", "charcoal": "black", "ebony": "black", "dark": "black",
    "brown": "brown", "tan": "brown", "beige": "brown", "coffee": "brown", "chocolate": "brown", "wood": "brown", "wooden": "brown", "khaki": "brown",
    "grey": "grey", "gray": "grey", "silver": "grey", "metallic": "grey",
}

ALL_COLORS: tuple[str, ...] = (
    "red", "turquoise", "violet", "white", "black", "brown",
    "blue", "green", "yellow", "orange", "pink", "grey", "any",
)


def _parse_query(text: str | None) -> tuple[list[str], set[str]]:
    if not text:
        return [], set()
    words = re.findall(r"[a-z0-9]+", text.lower())
    colors: list[str] = []
    for w in words:
        c = COLOR_ALIASES.get(w)
        if c and c not in colors:
            colors.append(c)
    return colors, set(words)


def _workspace_mask(shape: tuple[int, int], view: Any | None) -> tuple[np.ndarray, np.ndarray]:
    """Static workspace projection from calibrated table bounds minus rendered URDF robot mask."""
    h, w = shape
    rmask = np.zeros((h, w), dtype=bool)
    if view is not None and getattr(view, "robot", None) is not None:
        raw_r = np.asarray(view.robot, dtype=bool)
        if raw_r.shape == (h, w):
            rmask = cv2.dilate(raw_r.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            held = getattr(view, "_held", None)
            if isinstance(held, np.ndarray) and held.shape == (h, w):
                rmask = rmask | held

    ws = np.ones((h, w), dtype=bool)
    cam = getattr(view, "camera", None) if view is not None else None
    if cam is not None and hasattr(cam, "project") and hasattr(cam, "pose"):
        try:
            xs = np.linspace(float(TABLE_X[0]), float(TABLE_X[1]), 9)
            ys = np.linspace(float(TABLE_Y[0]), float(TABLE_Y[1]), 9)
            zs = np.linspace(float(TABLE_Z), float(TABLE_Z) + 0.40, 5)
            grid = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=float)
            px, depth = cam.project(grid)
            ahead = (
                (depth > 0.04)
                & (px[:, 0] >= -w)
                & (px[:, 0] <= 2 * w)
                & (px[:, 1] >= -h)
                & (px[:, 1] <= 2 * h)
            )
            if np.count_nonzero(ahead) >= 6:
                pts = np.clip(px[ahead], [-10, -10], [w + 10, h + 10]).astype(np.float32)
                hull_pts = cv2.convexHull(pts).astype(np.int32)
                poly = np.zeros((h, w), dtype=np.uint8)
                cv2.fillConvexPoly(poly, hull_pts, 1)
                ws = poly > 0
        except Exception:
            pass
    return ws & (~rmask), rmask


def _background_lab(lab: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float]]:
    h, w = lab.shape[:2]
    vals = lab[valid] if np.count_nonzero(valid) >= 100 else lab.reshape(-1, 3)
    med_l, med_a, med_b = (float(v) for v in np.median(vals, axis=0))
    clean = lab.copy()
    if np.count_nonzero(~valid) > 0:
        clean[~valid] = (med_l, med_a, med_b)
    sw, sh = max(16, w // 10), max(12, h // 10)
    small = cv2.resize(clean, (sw, sh), interpolation=cv2.INTER_AREA)
    ksize = 15 if min(sw, sh) >= 15 else (min(sw, sh) | 1)
    bg_small = cv2.medianBlur(small.astype(np.uint8), ksize).astype(np.float32)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return bg, (med_l, med_a, med_b)


def _color_band_mask(
    color: str,
    rgb: np.ndarray,
    hsv: np.ndarray,
    lab: np.ndarray,
    bg: np.ndarray,
    med_lab: tuple[float, float, float],
    valid: np.ndarray,
) -> np.ndarray:
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    dl = L - bg[:, :, 0]
    da = A - bg[:, :, 1]
    db = B - bg[:, :, 2]
    dab = np.hypot(da, db)
    med_dab = np.hypot(A - med_lab[1], B - med_lab[2])
    R, G, Bl = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)

    if color == "red":
        m = (((H >= 165) | (H <= 6)) & (S >= 100) & (V >= 50) & (R - G >= 45)) & valid
    elif color == "turquoise":
        m = ((H >= 80) & (H <= 104) & (S >= 60) & (V >= 55) & (med_dab >= 18.0) & (G - R >= 20) & (Bl - R >= 20)) & valid
    elif color == "violet":
        m = ((((H >= 118) & (H <= 165) & (S >= 30) & (V >= 55))
              | ((B - med_lab[2] <= -10.0) & (A - med_lab[1] >= 0.0) & (med_dab >= 16.0)))
             & (Bl - G >= 12)) & valid
    elif color == "blue":
        m = ((H >= 100) & (H <= 130) & (S >= 65) & (V >= 45) & (Bl - R >= 30)) & valid
    elif color == "green":
        m = ((H >= 36) & (H <= 80) & (S >= 50) & (V >= 40) & (G - R >= 20)) & valid
    elif color == "yellow":
        m = ((H >= 18) & (H <= 36) & (S >= 50) & (V >= 90) & (G - Bl >= 35) & (med_dab >= 16.0)) & valid
    elif color == "orange":
        m = ((H >= 6) & (H <= 18) & (S >= 130) & (V >= 90) & (med_dab >= 18.0)) & valid
    elif color == "pink":
        m = (((H >= 145) | (H <= 9)) & (S >= 35) & (S <= 165) & (V >= 140) & (A - med_lab[1] >= 12.0)) & valid
    elif color == "white":
        m = ((S <= 40) & (V >= 185) & ((dl >= 28.0) | (L - med_lab[0] >= 28.0))) & valid
    elif color == "black":
        m = ((V >= 10) & (V <= 65) & (S <= 55) & ((dl <= -40.0) | (L - med_lab[0] <= -40.0))) & valid
    elif color == "brown":
        m = ((H <= 20) & (S >= 25) & (S <= 120) & (V >= 30) & (V <= 170) & (R - Bl >= 12) & ((dl <= -15.0) | (med_dab >= 12.0))) & valid
    elif color == "grey":
        m = ((S <= 35) & (V >= 65) & (V <= 180) & (np.abs(dl) >= 18.0) & (np.abs(R - Bl) <= 15)) & valid
    else:
        m = ((dab >= 15.0) | (dl >= 30.0) | (dl <= -38.0)) & valid

    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    m = binary_fill_holes(m) & valid
    return m


class LocalGeometricSegmenter:
    """Task-agnostic local pure-RGB segmenter based on color bands, Lab contrast, and flood fill."""

    accepts_view = True

    def __init__(self) -> None:
        pass

    def health(self) -> dict[str, Any]:
        return {"ok": True, "mode": "local_rgb"}

    def close(self) -> None:
        pass

    def _extract_components(
        self,
        mask: np.ndarray,
        min_area: int = 30,
        max_share: float = 0.35,
    ) -> list[tuple[np.ndarray, tuple[int, int, int, int], int]]:
        h, w = mask.shape
        max_area = int(max_share * h * w)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        out: list[tuple[np.ndarray, tuple[int, int, int, int], int]] = []
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            x0, y0, bw, bh = (int(stats[i, k]) for k in range(4))
            if bh < 6 or bw < 6:
                continue
            comp = labels == i
            comp_filled = binary_fill_holes(comp)
            area_filled = int(np.count_nonzero(comp_filled))
            if area_filled <= max_area:
                comp = comp_filled
                area = area_filled
            out.append((comp, (x0, y0, x0 + bw - 1, y0 + bh - 1), area))
        return out

    @staticmethod
    def _score_candidate(
        box: tuple[int, int, int, int],
        area: int,
        image_area: int,
        has_color: bool,
        cname: str,
    ) -> float:
        x0, y0, x1, y1 = box
        bw = max(1, x1 - x0 + 1)
        bh = max(1, y1 - y0 + 1)
        extent = area / float(bw * bh)
        rel_area = area / float(max(image_area, 1))
        size_score = min(1.0, area / 800.0) if rel_area <= 0.12 else max(0.3, 1.0 - (rel_area - 0.12) * 3.0)
        score = 0.45 + 0.30 * size_score + 0.10 * min(1.0, extent / 0.55)
        if has_color:
            score += 0.08
        elif cname == "any":
            score -= 0.08
        return float(np.clip(score, 0.25, 0.96))

    def _segment_points(
        self,
        rgb: np.ndarray,
        hsv: np.ndarray,
        lab: np.ndarray,
        bg: np.ndarray,
        med_lab: tuple[float, float, float],
        valid: np.ndarray,
        rmask: np.ndarray,
        points: list[tuple[float, float]],
        labels: list[int] | None,
    ) -> list[Segment]:
        h, w = rgb.shape[:2]
        lbls = [1] * len(points) if labels is None else [int(v) for v in labels]
        pos_pts = [
            (min(max(int(round(x)), 0), w - 1), min(max(int(round(y)), 0), h - 1))
            for (x, y), l in zip(points, lbls) if l == 1
        ]
        neg_pts = [
            (min(max(int(round(x)), 0), w - 1), min(max(int(round(y)), 0), h - 1))
            for (x, y), l in zip(points, lbls) if l == 0
        ]
        if not pos_pts:
            return []

        x0, y0 = pos_pts[0]
        allow = ~rmask if not rmask[y0, x0] else np.ones((h, w), dtype=bool)
        base_mask = valid if valid[y0, x0] else allow
        dl = lab[:, :, 0] - bg[:, :, 0]
        dab = np.hypot(lab[:, :, 1] - bg[:, :, 1], lab[:, :, 2] - bg[:, :, 2])
        med_dab = np.hypot(lab[:, :, 1] - med_lab[1], lab[:, :, 2] - med_lab[2])
        fg_raw = base_mask & ((dab >= 13.0) | (med_dab >= 14.0) | (dl >= 24.0) | (dl <= -32.0))
        fg_mask = cv2.morphologyEx(fg_raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        fg_mask = binary_fill_holes(fg_mask) & base_mask
        if not fg_mask[max(0, y0 - 2):min(h, y0 + 3), max(0, x0 - 2):min(w, x0 + 3)].any():
            return []

        candidates: list[Segment] = []
        for cname in ALL_COLORS:
            cmask = _color_band_mask(cname, rgb, hsv, lab, bg, med_lab, fg_mask)
            for comp, box, area in self._extract_components(cmask, min_area=20, max_share=0.35):
                patch = comp[max(0, y0 - 4):min(h, y0 + 5), max(0, x0 - 4):min(w, x0 + 5)]
                if not patch.any():
                    continue
                if any(comp[ny, nx] for nx, ny in neg_pts):
                    continue
                pos_hit = sum(
                    1 for px, py in pos_pts
                    if comp[max(0, py - 2):min(h, py + 3), max(0, px - 2):min(w, px + 3)].any()
                )
                size_sc = min(1.0, area / 600.0)
                sc = 0.65 + 0.18 * size_sc + 0.10 * (pos_hit / len(pos_pts)) - (0.08 if cname == "any" else 0.0)
                candidates.append(Segment(mask=comp, score=float(np.clip(sc, 0.30, 0.96)), area=area, box=box))

        lab_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        for tol, base_sc in ((10, 0.86), (16, 0.82), (24, 0.76)):
            ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
            ff_mask[1:-1, 1:-1][~fg_mask] = 1
            flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
            cv2.floodFill(lab_u8, ff_mask, (x0, y0), 0, (tol, tol, tol), (tol, tol, tol), flags)
            region = (ff_mask[1:-1, 1:-1] == 255) & fg_mask
            region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            region = binary_fill_holes(region) & fg_mask
            area = int(np.count_nonzero(region))
            if area < 20 or area > int(0.30 * h * w):
                continue
            if any(region[ny, nx] for nx, ny in neg_pts):
                continue
            candidates.append(Segment(mask=region, score=float(base_sc), area=area, box=_box_of(region)))

        return self._dedup(candidates)

    def _segment_box(
        self,
        rgb: np.ndarray,
        lab: np.ndarray,
        bg: np.ndarray,
        allow: np.ndarray,
        box: tuple[float, float, float, float],
    ) -> list[Segment]:
        h, w = rgb.shape[:2]
        bx0, by0, bx1, by1 = (int(round(v)) for v in box)
        x0, x1 = max(0, min(bx0, bx1)), min(w - 1, max(bx0, bx1))
        y0, y1 = max(0, min(by0, by1)), min(h - 1, max(by0, by1))
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            return []
        in_box = np.zeros((h, w), dtype=bool)
        in_box[y0:y1 + 1, x0:x1 + 1] = True
        in_box &= allow
        de = np.linalg.norm(lab - bg, axis=2)
        sub_de = de[y0:y1 + 1, x0:x1 + 1]
        thresh = max(12.0, float(np.percentile(sub_de, 45)))
        fg = (de >= thresh) & in_box
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        fg = binary_fill_holes(fg) & in_box
        comps = self._extract_components(fg, min_area=15, max_share=0.5)
        if not comps:
            area = int(np.count_nonzero(in_box))
            return [Segment(mask=in_box, score=0.55, area=area, box=_box_of(in_box))] if area >= 15 else []
        comps.sort(key=lambda item: item[2], reverse=True)
        return [Segment(mask=c, score=0.85, area=a, box=b) for c, b, a in comps[:4]]

    @staticmethod
    def _dedup(segments: list[Segment], iou_thresh: float = 0.80, contain_thresh: float = 0.88) -> list[Segment]:
        kept: list[Segment] = []
        for seg in sorted(segments, key=lambda s: (-s.score, -s.area)):
            skip = False
            for k in kept:
                inter = int(np.count_nonzero(seg.mask & k.mask))
                if inter == 0:
                    continue
                union = int(np.count_nonzero(seg.mask | k.mask))
                if inter / max(1, union) > iou_thresh:
                    skip = True
                    break
                if max(seg.area, k.area) <= 4500 and inter / max(1, min(seg.area, k.area)) > contain_thresh:
                    skip = True
                    break
            if not skip:
                kept.append(seg)
        return kept

    def segment(
        self,
        image: np.ndarray,
        *,
        text: str | None = None,
        points: list[tuple[float, float]] | None = None,
        labels: list[int] | None = None,
        box: tuple[float, float, float, float] | None = None,
        threshold: float = 0.25,
        min_score: float | None = None,
        mask_threshold: float = 0.0,
        max_masks: int = 8,
        view: Any | None = None,
        **kwargs: Any,
    ) -> list[Segment]:
        if text is None and "query" in kwargs:
            text = kwargs.pop("query")
        if min_score is not None:
            threshold = float(min_score)
        rgb = np.asarray(image, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB uint8 image, got {rgb.shape}")
        h, w = rgb.shape[:2]
        valid, rmask = _workspace_mask((h, w), view)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        bg, med_lab = _background_lab(lab, valid)

        if points is not None:
            out = self._segment_points(rgb, hsv, lab, bg, med_lab, valid, rmask, points, labels)
            return out[:max_masks]

        if box is not None:
            out = self._segment_box(rgb, lab, bg, ~rmask, box)
            return out[:max_masks]

        colors, words = _parse_query(text)
        if words & {"floor", "table", "tabletop", "surface"}:
            dab = np.hypot(lab[:, :, 1] - bg[:, :, 1], lab[:, :, 2] - bg[:, :, 2])
            dl = lab[:, :, 0] - bg[:, :, 0]
            fg = ((dab > 14.0) | (dl > 28.0) | (dl < -36.0)) & valid
            bare = valid & (~fg)
            area = int(np.count_nonzero(bare))
            if area >= 60:
                return [Segment(mask=bare, score=0.95, area=area, box=_box_of(bare))]
            return []

        candidates: list[Segment] = []
        target_colors = colors if colors else list(ALL_COLORS)
        img_area = h * w
        for cname in target_colors:
            cmask = _color_band_mask(cname, rgb, hsv, lab, bg, med_lab, valid)
            for comp, cbox, area in self._extract_components(cmask, min_area=35, max_share=0.35):
                sc = self._score_candidate(cbox, area, img_area, bool(colors), cname)
                candidates.append(Segment(mask=comp, score=sc, area=area, box=cbox))

        deduped = [s for s in self._dedup(candidates) if s.score >= threshold]
        return deduped[:max_masks]


class LocalRGBSegmenter(LocalGeometricSegmenter):
    """Pure-RGB local geometric instance segmenter."""
