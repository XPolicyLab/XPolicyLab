"""Read-only MP4 preview decoder, motion-event summarizer, and visual comparison card builder."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from e5prit_rua.core.robot.schema import Observation

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

FORBIDDEN_SUFFIXES = frozenset(
    {".parquet", ".hdf5", ".h5", ".npz", ".pt", ".pth", ".pkl", ".usd", ".usda", ".usdc"}
)
CAMERA_VIDEO_NAMES: dict[str, tuple[str, ...]] = {
    "head": ("cam_head.mp4", "head.mp4"),
    "left_wrist": ("cam_left_wrist.mp4", "left_wrist.mp4"),
    "right_wrist": ("cam_right_wrist.mp4", "right_wrist.mp4"),
}
_WRIST_CHANNELS = ("left_wrist", "right_wrist")
_TILE_COMPACT = (320, 240)
_TILE_COMPARE = (400, 300)


@dataclass
class ClipFrames:
    """Subsampled RGB streams, keyframe indices, and role summary for one preview clip."""

    ep_idx: int
    total_frames: int
    frames: dict[str, list[np.ndarray]]
    blueprint: dict[str, Any]
    keyframes: list[int]


@dataclass(frozen=True)
class _RoiBlob:
    score: float
    mean_edge_gain: float
    x_min: int
    y_min: int
    x_max: int
    y_max: int


# --- image composition & salient ROI detection ---

def _render_captioned_tile(rgb: np.ndarray, label: str, dims: tuple[int, int]) -> Image.Image:
    tile = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize(dims, Image.Resampling.BILINEAR)
    painter = ImageDraw.Draw(tile)
    painter.rectangle((0, 0, dims[0], 18), fill=(15, 18, 24))
    painter.text((6, 3), label[:64], fill=(245, 245, 245))
    return tile


def _pack_contact_sheet(tiles: Sequence[Image.Image], columns: int, gutter: int = 4) -> Image.Image:
    if not tiles:
        return Image.new("RGB", _TILE_COMPACT, (20, 20, 24))
    cell_w, cell_h = tiles[0].size
    cols = max(1, columns)
    rows = int(math.ceil(len(tiles) / cols))
    sheet = Image.new(
        "RGB",
        (cols * cell_w + (cols + 1) * gutter, rows * cell_h + (rows + 1) * gutter),
        (18, 20, 26),
    )
    for pos, img in enumerate(tiles):
        row_i, col_i = divmod(pos, cols)
        sheet.paste(img, (gutter + col_i * (cell_w + gutter), gutter + row_i * (cell_h + gutter)))
    return sheet


def _pair_roi_strip(
    crops: Sequence[tuple[np.ndarray, tuple[int, int, int, int]]],
    dims: tuple[int, int] = _TILE_COMPARE,
) -> np.ndarray:
    if len(crops) <= 1:
        return crops[0][0]
    total_w, total_h = dims
    pane_w = (total_w - 4) // 2
    canvas = Image.new("RGB", (total_w, total_h), (22, 24, 30))
    for slot, (pixels, _) in enumerate(crops[:2]):
        resized = Image.fromarray(pixels).convert("RGB").resize((pane_w, total_h), Image.Resampling.BILINEAR)
        canvas.paste(resized, (slot * (pane_w + 4), 0))
    return np.asarray(canvas, dtype=np.uint8)


def _luma_gradient_norm(rgb_float: np.ndarray) -> np.ndarray:
    gray = 0.299 * rgb_float[..., 0] + 0.587 * rgb_float[..., 1] + 0.114 * rgb_float[..., 2]
    dx = np.diff(gray, axis=1, append=gray[:, -1:])
    dy = np.diff(gray, axis=0, append=gray[-1:, :])
    return np.hypot(dx, dy)


def _pixel_change_field(current: np.ndarray, baseline: np.ndarray, blur_px: int) -> np.ndarray:
    if blur_px > 0:
        filt = ImageFilter.BoxBlur(blur_px)
        cur_blur = np.asarray(Image.fromarray(current).filter(filt), dtype=np.float32)
        ref_blur = np.asarray(Image.fromarray(baseline).filter(filt), dtype=np.float32)
        return np.mean(np.abs(cur_blur - ref_blur), axis=-1)
    return np.mean(np.abs(current.astype(np.float32) - baseline.astype(np.float32)), axis=-1)


def _connected_blobs(
    active_grid: np.ndarray,
    weight_grid: np.ndarray,
    edge_grid: np.ndarray,
    block_px: int,
) -> list[_RoiBlob]:
    gh, gw = active_grid.shape
    seen = np.zeros((gh, gw), dtype=bool)
    blobs: list[_RoiBlob] = []
    for start_r in range(gh):
        for start_c in range(gw):
            if not active_grid[start_r, start_c] or seen[start_r, start_c]:
                continue
            frontier: deque[tuple[int, int]] = deque([(start_r, start_c)])
            seen[start_r, start_c] = True
            total_w = 0.0
            total_eg = 0.0
            cells = 0
            r_lo = r_hi = start_r
            c_lo = c_hi = start_c
            while frontier:
                rr, cc = frontier.popleft()
                total_w += float(weight_grid[rr, cc])
                total_eg += float(edge_grid[rr, cc])
                cells += 1
                if rr < r_lo:
                    r_lo = rr
                elif rr > r_hi:
                    r_hi = rr
                if cc < c_lo:
                    c_lo = cc
                elif cc > c_hi:
                    c_hi = cc
                for ny in range(max(0, rr - 2), min(gh, rr + 3)):
                    for nx in range(max(0, cc - 2), min(gw, cc + 3)):
                        if active_grid[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            frontier.append((ny, nx))
            blobs.append(
                _RoiBlob(
                    score=total_w,
                    mean_edge_gain=total_eg / max(1, cells),
                    x_min=c_lo * block_px,
                    y_min=r_lo * block_px,
                    x_max=(c_hi + 1) * block_px,
                    y_max=(r_hi + 1) * block_px,
                )
            )
    return blobs


def _padded_crop_4x3(
    image: np.ndarray,
    bounds: tuple[int, int, int, int],
    *,
    pad_frac: float,
    min_w: int,
    min_h: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    img_h, img_w = image.shape[:2]
    bx0, by0, bx1, by1 = bounds
    cap_w, cap_h = int(img_w * 0.60), int(img_h * 0.60)
    span_w = min(cap_w, max(min_w, int((bx1 - bx0) * (1.0 + 2.0 * pad_frac))))
    span_h = min(cap_h, max(min_h, int((by1 - by0) * (1.0 + 2.0 * pad_frac))))
    if span_w * 3 < span_h * 4:
        span_w = min(cap_w, int(math.ceil(span_h * 4.0 / 3.0)))
    else:
        span_h = min(cap_h, int(math.ceil(span_w * 3.0 / 4.0)))
    mid_x, mid_y = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    x0 = int(np.clip(round(mid_x - 0.5 * span_w), 0, max(0, img_w - span_w)))
    y0 = int(np.clip(round(mid_y - 0.5 * span_h), 0, max(0, img_h - span_h)))
    x1, y1 = min(img_w, x0 + span_w), min(img_h, y0 + span_h)
    return image[y0:y1, x0:x1], (x0, y0, x1, y1)


def _select_diverse_blobs(
    blobs: list[_RoiBlob],
    limit: int,
    secondary_ratio: float,
) -> list[_RoiBlob]:
    positive = [b for b in blobs if b.mean_edge_gain >= -1.5]
    pool = sorted(positive if positive else blobs, key=lambda b: b.score, reverse=True)
    chosen = [pool[0]]
    lead_score = pool[0].score
    for item in pool[1:]:
        if len(chosen) >= max(1, int(limit)):
            break
        if item.score < float(secondary_ratio) * lead_score or item.mean_edge_gain < -1.5:
            continue
        cx, cy = 0.5 * (item.x_min + item.x_max), 0.5 * (item.y_min + item.y_max)
        far_enough = all(
            math.hypot(cx - 0.5 * (prev.x_min + prev.x_max), cy - 0.5 * (prev.y_min + prev.y_max)) >= 110.0
            for prev in chosen
        )
        if far_enough:
            chosen.append(item)
    chosen.sort(key=lambda b: 0.5 * (b.x_min + b.x_max))
    return chosen


def _detect_salient_crops(
    cur_rgb: np.ndarray,
    ref_rgb: Optional[np.ndarray],
    *,
    max_clusters: int = 2,
    pad_frac: float = 0.24,
    min_w: int = 160,
    min_h: int = 120,
    elevated_mask: Optional[np.ndarray] = None,
    blur_radius: int = 0,
    min_secondary_ratio: float = 0.14,
) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """Locate changed foreground patches weighted toward added edge detail."""
    img_h, img_w = cur_rgb.shape[:2]

    def _default_crop() -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
        box = (img_w // 4, int(img_h * 0.08), (3 * img_w) // 4, int(img_h * 0.68))
        return [(cur_rgb[box[1] : box[3], box[0] : box[2]], box)]

    if ref_rgb is None or ref_rgb.shape != cur_rgb.shape:
        return _default_crop()

    blur_px = int(blur_radius)
    delta_map = _pixel_change_field(cur_rgb, ref_rgb, blur_px)
    horizon_h = max(16, int(img_h * 0.76))
    band = delta_map[:horizon_h, :]
    cutoff = max(14.0 if blur_px > 0 else 20.0, float(np.percentile(band, 93)))
    foreground = band >= cutoff
    if int(foreground.sum()) < 25:
        return _default_crop()

    cur_top = cur_rgb[:horizon_h, :].astype(np.float32)
    ref_top = ref_rgb[:horizon_h, :].astype(np.float32)
    edge_delta = _luma_gradient_norm(cur_top) - _luma_gradient_norm(ref_top)
    gain_factor = np.where(
        edge_delta >= 0.0,
        1.0 + 2.5 * np.minimum(edge_delta, 60.0) / 25.0,
        np.maximum(0.15, 1.0 + edge_delta / 18.0),
    )
    importance = band * gain_factor
    if elevated_mask is not None and elevated_mask.shape == (img_h, img_w):
        raised = np.asarray(elevated_mask[:horizon_h, :], dtype=bool)
        if int(raised.sum()) >= 40:
            importance = importance * np.where(raised, 4.0, 0.25)

    cell = 8
    gh, gw = max(1, horizon_h // cell), max(1, img_w // cell)
    crop_h, crop_w = gh * cell, gw * cell
    active_g = foreground[:crop_h, :crop_w].reshape(gh, cell, gw, cell).mean(axis=(1, 3)) >= 0.12
    weight_g = importance[:crop_h, :crop_w].reshape(gh, cell, gw, cell).mean(axis=(1, 3))
    edge_g = edge_delta[:crop_h, :crop_w].reshape(gh, cell, gw, cell).mean(axis=(1, 3))
    blobs = _connected_blobs(active_g, weight_g, edge_g, cell)
    if not blobs:
        ys, xs = np.nonzero(foreground)
        tight = (
            int(np.percentile(xs, 3)),
            int(np.percentile(ys, 3)),
            int(np.percentile(xs, 97)),
            int(np.percentile(ys, 97)),
        )
        return [_padded_crop_4x3(cur_rgb, tight, pad_frac=pad_frac, min_w=min_w, min_h=min_h)]

    chosen = _select_diverse_blobs(blobs, max_clusters, min_secondary_ratio)
    return [
        _padded_crop_4x3(
            cur_rgb,
            (b.x_min, b.y_min, b.x_max, b.y_max),
            pad_frac=pad_frac,
            min_w=min_w,
            min_h=min_h,
        )
        for b in chosen
    ]


# --- temporal motion & contact event analysis ---

def _estimate_pinch_signal(wrist_seq: Sequence[np.ndarray]) -> np.ndarray:
    """Derive a normalized [0, 1] jaw-closure curve from lower-frame contrast."""
    if not wrist_seq:
        return np.zeros(0, dtype=np.float64)
    raw_scores: list[float] = []
    for frame in wrist_seq:
        fh, fw = frame.shape[:2]
        patch = frame[int(fh * 0.65) : int(fh * 0.96), int(fw * 0.18) : int(fw * 0.82)]
        luma = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
        q25, q75 = float(np.percentile(luma, 25)), float(np.percentile(luma, 75))
        if q75 - q25 < 8.0:
            raw_scores.append(0.0)
            continue
        shadow_cols = (luma <= min(q25 + 1.0, q75 - 12.0)).mean(axis=0)
        width = len(shadow_cols)
        split_a, split_b = width // 3, (2 * width) // 3
        center_mean = float(shadow_cols[split_a:split_b].mean())
        flank_mean = float(0.5 * (shadow_cols[:split_a].mean() + shadow_cols[split_b:].mean()))
        raw_scores.append(center_mean - flank_mean)
    curve = np.asarray(raw_scores, dtype=np.float64)
    low, high = float(np.percentile(curve, 5)), float(np.percentile(curve, 95))
    if high - low < 1e-4:
        return np.zeros_like(curve)
    return np.clip((curve - low) / (high - low), 0.0, 1.0)


def _frame_delta_magnitude(sequence: Sequence[np.ndarray]) -> np.ndarray:
    count = len(sequence)
    if count < 2:
        return np.zeros(count, dtype=np.float64)
    energy = np.zeros(count, dtype=np.float64)
    prior = sequence[0][::4, ::4].astype(np.float32)
    for step in range(1, count):
        curr = sequence[step][::4, ::4].astype(np.float32)
        energy[step] = float(np.mean(np.abs(curr - prior)))
        prior = curr
    return energy


def _classify_arm_topology(
    left_on: np.ndarray,
    right_on: np.ndarray,
    pinch_l: np.ndarray,
    pinch_r: np.ndarray,
    count: int,
) -> str:
    min_active = max(2, int(0.05 * count))
    uses_l = int(left_on.sum()) >= min_active
    uses_r = int(right_on.sum()) >= min_active
    if not (uses_l and uses_r):
        return "single_actor"
    if int(((pinch_l > 0.65) & (pinch_r > 0.65)).sum()) >= 2:
        return "donor_to_receiver_handover"
    if int((left_on & right_on).sum()) >= max(2, int(0.10 * count)):
        return "bimanual_coordinated"
    return "bimanual_sequential"


def _choose_salient_indices(
    head_energy: np.ndarray,
    pinch_l: np.ndarray,
    pinch_r: np.ndarray,
    count: int,
) -> list[int]:
    if count <= 8:
        return list(range(count))
    norm_head = head_energy / max(float(head_energy.max()), 1e-3)
    salience = norm_head + 2.0 * np.abs(np.gradient(pinch_l)) + 2.0 * np.abs(np.gradient(pinch_r))
    chosen = {0, count - 1}
    boundaries = np.linspace(0, count - 1, 5, dtype=int)
    for seg in range(4):
        start_i, end_i = int(boundaries[seg]), int(boundaries[seg + 1])
        if end_i > start_i:
            chosen.add(start_i + int(np.argmax(salience[start_i : end_i + 1])))
    spacing = max(1, count // 12)
    for ranked in np.argsort(salience)[::-1]:
        if len(chosen) >= 8:
            break
        cand = int(ranked)
        if all(abs(cand - existing) >= spacing for existing in chosen):
            chosen.add(cand)
    if len(chosen) < 8:
        for fallback in np.linspace(0, count - 1, 8, dtype=int):
            chosen.add(int(fallback))
            if len(chosen) >= 8:
                break
    return sorted(chosen)[:8]


def _detect_pinch_transitions(
    pinch_l: np.ndarray,
    pinch_r: np.ndarray,
    count: int,
) -> list[dict[str, Any]]:
    if count < 8:
        return []
    kernel = np.array([0.2, 0.6, 0.2])
    raw_hits: list[tuple[float, int, str, str]] = []
    for side, signal in (("left", pinch_l), ("right", pinch_r)):
        slope = np.gradient(signal)
        if len(slope) >= 5:
            slope = np.convolve(slope, kernel, mode="same")
        for idx in range(1, count - 1):
            val = float(slope[idx])
            if abs(val) >= 0.065:
                raw_hits.append((abs(val), idx, side, "grasp" if val > 0.0 else "release"))
    raw_hits.sort(key=lambda entry: entry[0], reverse=True)
    min_sep = max(2, count // 16)
    selected: list[tuple[int, str, str]] = []
    for _, idx, side, event_kind in raw_hits:
        if len(selected) >= 10:
            break
        if all(abs(idx - prev_i) >= min_sep or side != prev_side for prev_i, prev_side, _ in selected):
            selected.append((idx, side, event_kind))
    selected.sort(key=lambda entry: entry[0])
    denom = max(1, count - 1)
    return [
        {"frame_idx": int(idx), "pct": round(100.0 * idx / denom, 1), "arm": side, "kind": event_kind}
        for idx, side, event_kind in selected
    ]


def _summarize_clip(ep_idx: int, streams: dict[str, list[np.ndarray]], total_frames: int) -> ClipFrames:
    head_seq = streams["head"]
    n_frames = len(head_seq)
    left_seq = streams.get("left_wrist", [])
    right_seq = streams.get("right_wrist", [])
    e_head = _frame_delta_magnitude(head_seq)
    e_left = _frame_delta_magnitude(left_seq) if len(left_seq) == n_frames else np.zeros(n_frames)
    e_right = _frame_delta_magnitude(right_seq) if len(right_seq) == n_frames else np.zeros(n_frames)
    pinch_l = _estimate_pinch_signal(left_seq) if len(left_seq) == n_frames else np.zeros(n_frames)
    pinch_r = _estimate_pinch_signal(right_seq) if len(right_seq) == n_frames else np.zeros(n_frames)

    l_active = e_left > max(1.0, float(np.percentile(e_left, 65))) if n_frames > 4 else np.zeros(n_frames, dtype=bool)
    r_active = (
        e_right > max(1.0, float(np.percentile(e_right, 65))) if n_frames > 4 else np.zeros(n_frames, dtype=bool)
    )
    topology = _classify_arm_topology(l_active, r_active, pinch_l, pinch_r, n_frames)
    h_cut = max(1.5, float(np.percentile(e_head, 75))) if n_frames > 4 else 5.0
    passive_motion = bool(int(((e_head > h_cut) & (~l_active) & (~r_active)).sum()) >= max(2, int(0.06 * n_frames)))
    key_indices = _choose_salient_indices(e_head, pinch_l, pinch_r, n_frames)
    transitions = _detect_pinch_transitions(pinch_l, pinch_r, n_frames)
    denom = max(1, n_frames - 1)
    summary = {
        "episode_idx": ep_idx,
        "sampled_frames": n_frames,
        "total_video_frames": total_frames,
        "role_topology": topology,
        "arm_binding_note": (
            "Assign arm roles dynamically from live geometry; preview left and right roles may swap at runtime."
        ),
        "external_scene_motion_detected": passive_motion,
        "keyframes_pct": [round(100.0 * idx / denom, 1) for idx in key_indices],
        "contact_events": transitions,
    }
    return ClipFrames(ep_idx=ep_idx, total_frames=total_frames, frames=streams, blueprint=summary, keyframes=key_indices)


# --- read-only MP4 validation, metadata probing & decoding ---

def _is_safe_mp4_file(target: Path) -> bool:
    """Confirm ``target`` is a regular non-symlink MP4 carrying an ftyp container header."""
    if not target.is_file() or target.is_symlink():
        return False
    suffix = target.suffix.lower()
    if suffix != ".mp4" or suffix in FORBIDDEN_SUFFIXES:
        return False
    try:
        magic = target.read_bytes()[:16]
    except OSError:
        return False
    return len(magic) >= 12 and magic[4:8] == b"ftyp"


_FLAT_STREAM_RE = re.compile(
    r"^(?:(?P<pre>.+?)[_-])?(?P<ch>cam_head|cam_left_wrist|cam_right_wrist|left_wrist|right_wrist|head)(?:[_-](?P<post>.+))?$",
    re.IGNORECASE,
)


def _match_stream_channel(filename: str) -> tuple[str, tuple[str, str]] | None:
    stem = Path(filename).stem.lower()
    hit = _FLAT_STREAM_RE.match(stem)
    if not hit:
        return None
    raw_ch = hit.group("ch").lower()
    channel = raw_ch[4:] if raw_ch.startswith("cam_") else raw_ch
    ep_key = ((hit.group("pre") or "").strip().lower(), (hit.group("post") or "").strip().lower())
    return channel, ep_key


def _is_regular_dir(path: Path) -> bool:
    return not path.is_symlink() and path.is_dir()


def _discover_preview_episodes(root: Path, scenario_id: str) -> tuple[str, list[dict[str, Path]]]:
    stem = scenario_id[:-7] if scenario_id.endswith("_random") else scenario_id
    search_roots: list[Path] = []
    if _is_regular_dir(root):
        search_roots.append(root)
    for base_dir in (root, root / "RoboDojo", root / "data", root / "data" / "RoboDojo"):
        if base_dir is not root:
            # Verify every intermediate hop is a regular non-symlink directory.
            hop = root
            hops_ok = _is_regular_dir(hop)
            for part in base_dir.relative_to(root).parts:
                if not hops_ok:
                    break
                hop = hop / part
                hops_ok = _is_regular_dir(hop)
            if not hops_ok:
                continue
        for variant in (scenario_id, stem):
            variant_dir = base_dir / variant
            if not _is_regular_dir(variant_dir):
                continue
            arx_dir = variant_dir / "arx_x5"
            if not _is_regular_dir(arx_dir):
                continue
            candidate = arx_dir / "preview_video"
            if _is_regular_dir(candidate) and candidate not in search_roots:
                search_roots.append(candidate)

    for pv in search_roots:
        episodes: list[dict[str, Path]] = []
        sub_dirs = [entry for entry in sorted(pv.iterdir()) if entry.is_dir() and not entry.is_symlink()]
        for entry in sub_dirs:
            stream_map: dict[str, Path] = {}
            for channel, candidates in CAMERA_VIDEO_NAMES.items():
                for fn in candidates:
                    fp = entry / fn
                    if _is_safe_mp4_file(fp):
                        stream_map[channel] = fp
                        break
            if "head" in stream_map:
                episodes.append(stream_map)
        if episodes:
            return stem, episodes

        grouped: dict[tuple[str, str], dict[str, Path]] = {}
        for item in sorted(pv.iterdir()):
            if not _is_safe_mp4_file(item):
                continue
            parsed = _match_stream_channel(item.name)
            if parsed is None:
                continue
            channel, ep_key = parsed
            bucket = grouped.setdefault(ep_key, {})
            # Prefer exact canonical filenames (cam_<channel>.mp4 / <channel>.mp4) over loose matches.
            if channel not in bucket or item.name.lower() in CAMERA_VIDEO_NAMES.get(channel, ()):
                bucket[channel] = item
        flat_episodes = [grouped[k] for k in sorted(grouped) if "head" in grouped[k]]
        if flat_episodes:
            return stem, flat_episodes
    return stem, []


def _probe_via_imageio(path: Path) -> Optional[int]:
    try:
        import imageio_ffmpeg  # type: ignore

        reader = imageio_ffmpeg.read_frames(str(path))
        try:
            header = next(reader)
            rate = float(header.get("fps") or 0.0)
            length = float(header.get("duration") or 0.0)
            estimate = int(round(rate * length)) if rate > 0.0 and length > 0.0 else 0
            return estimate if estimate > 0 else None
        finally:
            reader.close()
    except Exception:  # noqa: BLE001
        return None


def _probe_via_cv2(path: Path) -> Optional[int]:
    if cv2 is None:
        return None
    handle = cv2.VideoCapture(str(path))
    if not handle.isOpened():
        return None
    try:
        reported = int(handle.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return reported if reported > 0 else None
    finally:
        handle.release()


def _probe_via_ffprobe(path: Path) -> Optional[int]:
    binary = shutil.which("ffprobe")
    if not binary:
        return None
    cmd = [
        binary,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=nb_frames,nb_read_packets",
        "-of",
        "json",
        str(path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=15)
        stream = (json.loads(res.stdout).get("streams") or [{}])[0]
        raw_count = stream.get("nb_frames") or stream.get("nb_read_packets")
        if raw_count is not None and str(raw_count).isdigit() and int(raw_count) > 0:
            return int(raw_count)
    except Exception:  # noqa: BLE001
        return None
    return None


def _count_clip_frames(path: Path) -> Optional[int]:
    if not _is_safe_mp4_file(path):
        return None
    for probe in (_probe_via_imageio, _probe_via_cv2, _probe_via_ffprobe):
        found = probe(path)
        if found is not None:
            return found
    return None


def _collect_subsampled(
    stream: Iterable[np.ndarray],
    stride: int,
    cap: int,
    *,
    trim_to_cap: bool = False,
) -> tuple[list[np.ndarray], int]:
    kept: list[np.ndarray] = []
    seen = 0
    tail: Optional[np.ndarray] = None
    for frame in stream:
        tail = frame
        if seen % stride == 0:
            kept.append(frame)
        seen += 1
    if tail is not None and (not kept or not np.array_equal(kept[-1], tail)):
        kept.append(tail)
    if trim_to_cap and len(kept) > cap:
        picks = np.linspace(0, len(kept) - 1, cap).round().astype(int)
        kept = [kept[int(pos)] for pos in picks]
    return kept, max(seen, len(kept))


def _decode_via_imageio(path: Path, cap: int) -> Optional[tuple[list[np.ndarray], int]]:
    try:
        import imageio_ffmpeg  # type: ignore

        reader = imageio_ffmpeg.read_frames(str(path))
        try:
            meta = next(reader)
            width, height = int(meta["size"][0]), int(meta["size"][1])
            rate = float(meta.get("fps") or 0.0)
            dur = float(meta.get("duration") or 0.0)
            est = int(round(rate * dur)) if rate > 0.0 and dur > 0.0 else 0
            step = max(1, int(math.ceil(est / cap))) if est > cap else 1

            def _iter_rgb() -> Iterable[np.ndarray]:
                for chunk in reader:
                    if chunk:
                        yield np.frombuffer(chunk, dtype=np.uint8).reshape(height, width, 3).copy()

            frames, total = _collect_subsampled(_iter_rgb(), step, cap, trim_to_cap=True)
            return (frames, total) if frames else None
        finally:
            reader.close()
    except Exception:  # noqa: BLE001
        return None


def _decode_via_cv2(path: Path, cap: int) -> Optional[tuple[list[np.ndarray], int]]:
    if cv2 is None:
        return None
    handle = cv2.VideoCapture(str(path))
    if not handle.isOpened():
        return None
    try:
        total_hint = int(handle.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(math.ceil(total_hint / cap))) if total_hint > cap else 1

        def _iter_rgb() -> Iterable[np.ndarray]:
            while True:
                valid, bgr = handle.read()
                if not valid or bgr is None:
                    break
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        frames, total = _collect_subsampled(_iter_rgb(), step, cap)
        return (frames, total) if frames else None
    finally:
        handle.release()


def _decode_via_pyav(path: Path, cap: int) -> Optional[tuple[list[np.ndarray], int]]:
    try:
        import av  # type: ignore

        with av.open(str(path)) as bag:
            total_hint = int(bag.streams.video[0].frames or 0)
            step = max(1, int(math.ceil(total_hint / cap))) if total_hint > cap else 1
            frames, total = _collect_subsampled(
                (pkt.to_ndarray(format="rgb24") for pkt in bag.decode(video=0)),
                step,
                cap,
            )
            return (frames, total) if frames else None
    except Exception:  # noqa: BLE001
        return None


def _decode_via_ffmpeg(path: Path, cap: int) -> tuple[list[np.ndarray], int]:
    ff_bin = shutil.which("ffmpeg")
    probe_bin = shutil.which("ffprobe")
    if not ff_bin or not probe_bin:
        raise RuntimeError(f"no working MP4 decoder (cv2/imageio_ffmpeg/av/ffmpeg) could decode: {path}")
    probe_cmd = [
        probe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "json",
        str(path),
    ]
    probe_out = subprocess.run(probe_cmd, capture_output=True, text=True, check=True)
    dims = json.loads(probe_out.stdout)["streams"][0]
    width, height = int(dims["width"]), int(dims["height"])
    raw_bytes = subprocess.run(
        [ff_bin, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    frame_len = width * height * 3
    total = len(raw_bytes) // frame_len
    step = max(1, int(math.ceil(total / cap))) if total > cap else 1
    frames = [
        np.frombuffer(raw_bytes[pos * frame_len : (pos + 1) * frame_len], dtype=np.uint8)
        .reshape(height, width, 3)
        .copy()
        for pos in range(0, total, step)
    ]
    if total > 0 and (total - 1) % step != 0:
        end_i = total - 1
        frames.append(
            np.frombuffer(raw_bytes[end_i * frame_len : (end_i + 1) * frame_len], dtype=np.uint8)
            .reshape(height, width, 3)
            .copy()
        )
    return frames, total


def _read_subsampled_rgb(path: Path, max_frames: int = 300) -> tuple[list[np.ndarray], int]:
    """Read subsampled RGB frames from an MP4 using imageio-ffmpeg, OpenCV, PyAV, or ffmpeg."""
    if not _is_safe_mp4_file(path):
        raise ValueError(f"invalid or disallowed video path: {path}")
    for decoder in (_decode_via_imageio, _decode_via_cv2, _decode_via_pyav):
        result = decoder(path, max_frames)
        if result is not None:
            return result
    return _decode_via_ffmpeg(path, max_frames)


# --- card layout helpers ---

def _fill_wrist_tiles(
    ep_data: ClipFrames,
    picked_events: list[dict[str, Any]],
    tiles: list[Image.Image],
) -> None:
    present = [name for name in _WRIST_CHANNELS if name in ep_data.frames]
    if not present or len(tiles) >= 8:
        return
    total_n = len(ep_data.frames["head"])
    used_pcts = [float(item.get("pct", -100.0)) for item in picked_events]
    for frac in (0.15, 0.30, 0.45, 0.60, 0.72, 0.82, 0.90, 0.96):
        if len(tiles) >= 8:
            break
        pct_val = frac * 100.0
        if any(abs(pct_val - seen) < 7.0 for seen in used_pcts):
            continue
        fi = int(round(frac * (total_n - 1)))
        cam = present[len(tiles) % len(present)]
        if len(present) == 2 and fi > 0:
            deltas = [
                float(
                    np.mean(
                        np.abs(
                            ep_data.frames[ch][fi].astype(np.float32)
                            - ep_data.frames[ch][0].astype(np.float32)
                        )
                    )
                )
                for ch in present
            ]
            cam = present[0] if deltas[0] >= deltas[1] else present[1]
        tiles.append(_render_captioned_tile(ep_data.frames[cam][fi], f"{cam[0].upper()}-wrist t={pct_val:.0f}%", _TILE_COMPACT))
        used_pcts.append(pct_val)


def _compose_invariant_tiles(primary: ClipFrames, secondary: Optional[ClipFrames]) -> list[Image.Image]:
    tiles: list[Image.Image] = []
    bundle = (primary, secondary) if secondary is not None else (primary,)
    for clip in bundle:
        head_seq = clip.frames["head"]
        tiles.append(_render_captioned_tile(head_seq[0], f"ep{clip.ep_idx} INIT 0%", _TILE_COMPACT))
        tiles.append(_render_captioned_tile(head_seq[-1], f"ep{clip.ep_idx} GOAL 100% FULL", _TILE_COMPACT))
        rois = _detect_salient_crops(head_seq[-1], head_seq[0], max_clusters=2)
        tag = f"ep{clip.ep_idx} GOAL DUAL ROI" if len(rois) > 1 else f"ep{clip.ep_idx} GOAL ROI ZOOM"
        tiles.append(_render_captioned_tile(_pair_roi_strip(rois, _TILE_COMPACT), tag, _TILE_COMPACT))
    if all(ch in primary.frames for ch in _WRIST_CHANNELS):
        tiles.append(
            _render_captioned_tile(
                primary.frames["left_wrist"][-1],
                f"ep{primary.ep_idx} GOAL LEFT_WRIST (t=100%)",
                _TILE_COMPACT,
            )
        )
        tiles.append(
            _render_captioned_tile(
                primary.frames["right_wrist"][-1],
                f"ep{primary.ep_idx} GOAL RIGHT_WRIST (t=100%)",
                _TILE_COMPACT,
            )
        )
        if secondary is not None and all(ch in secondary.frames for ch in _WRIST_CHANNELS):
            pair = _pair_roi_strip(
                [(secondary.frames["left_wrist"][-1], (0, 0, 1, 1)), (secondary.frames["right_wrist"][-1], (0, 0, 1, 1))],
                _TILE_COMPACT,
            )
            tiles.append(_render_captioned_tile(pair, "ep1 GOAL L+R WRISTS (t=100%)", _TILE_COMPACT))
        else:
            pair = _pair_roi_strip(
                [(primary.frames["left_wrist"][0], (0, 0, 1, 1)), (primary.frames["right_wrist"][0], (0, 0, 1, 1))],
                _TILE_COMPACT,
            )
            tiles.append(_render_captioned_tile(pair, f"ep{primary.ep_idx} INIT L+R WRISTS (t=0%)", _TILE_COMPACT))
    return tiles


def _crop_explicit_box(
    obs: Observation,
    camera: str,
    box_xyxy: Sequence[int],
) -> tuple[np.ndarray, tuple[int, int, int, int], str]:
    pixels = obs.cameras[camera].rgb
    ph, pw = pixels.shape[:2]
    x0 = int(np.clip(box_xyxy[0], 0, pw - 2))
    y0 = int(np.clip(box_xyxy[1], 0, ph - 2))
    x1 = int(np.clip(box_xyxy[2], x0 + 2, pw))
    y1 = int(np.clip(box_xyxy[3], y0 + 2, ph))
    return pixels[y0:y1, x0:x1], (x0, y0, x1, y1), f"LIVE {camera} ZOOM [{x0},{y0},{x1},{y1}]"


def _render_wrist_goal_plate(
    obs: Observation,
    primary: ClipFrames,
    target_dir: Path,
    initial_wrist_rgbs: Optional[Mapping[str, np.ndarray]],
) -> Optional[Path]:
    shared = [ch for ch in _WRIST_CHANNELS if ch in obs.cameras and ch in primary.frames]
    if not shared:
        return None
    cells: list[Image.Image] = []
    for ch in shared:
        live_img = obs.cameras[ch].rgb
        goal_img = primary.frames[ch][-1]
        base_live = None if initial_wrist_rgbs is None else initial_wrist_rgbs.get(ch)
        upper = ch.upper()
        cells.append(_render_captioned_tile(live_img, f"LIVE {upper} (tick={obs.tick})", _TILE_COMPARE))
        cells.append(_render_captioned_tile(goal_img, f"REFERENCE ep0 GOAL {upper} (t=100%)", _TILE_COMPARE))
        live_roi = _detect_salient_crops(live_img, base_live, max_clusters=1, min_w=140, min_h=105, blur_radius=6)
        ref_roi = _detect_salient_crops(goal_img, primary.frames[ch][0], max_clusters=1, min_w=140, min_h=105, blur_radius=6)
        cells.append(
            _render_captioned_tile(_pair_roi_strip(live_roi, _TILE_COMPARE), f"LIVE {upper} CHANGED ROI ZOOM", _TILE_COMPARE)
        )
        cells.append(
            _render_captioned_tile(_pair_roi_strip(ref_roi, _TILE_COMPARE), f"REF ep0 {upper} GOAL ROI ZOOM", _TILE_COMPARE)
        )
    dest = target_dir / f"live_vs_demo_wrists_t{obs.tick}.jpg"
    _pack_contact_sheet(cells, columns=2).save(dest, format="JPEG", quality=92)
    return dest


class ReferenceClipAnalyzer:
    """Episode-scoped reader for read-only MP4 preview clips and live visual comparison plates."""

    def __init__(self, scenario_id: str, clip_root: Optional[str | Path] = None) -> None:
        self.scenario_id = str(scenario_id)
        raw_root = clip_root if clip_root is not None else os.environ.get("E5PRIT_RUA_DEMO_VIDEO_ROOT", "")
        raw_path = Path(raw_root).expanduser() if str(raw_root).strip() else None
        if raw_path is None or raw_path.is_symlink():
            self.clip_root: Optional[Path] = None
        else:
            self.clip_root = raw_path.resolve()
        self._clip_cache: dict[int, ClipFrames] = {}
        self._episode_index: Optional[list[dict[str, Path]]] = None
        self._stem_id: str = self.scenario_id
        self._ticks_probed: bool = False
        self._median_ticks: Optional[int] = None

    def clear_cache(self) -> None:
        self._clip_cache.clear()
        self._episode_index = None
        self._ticks_probed = False
        self._median_ticks = None

    def available(self) -> bool:
        return bool(self._indexed_episodes())

    def reference_ticks(self) -> Optional[int]:
        """Return the median frame count across unique head-camera preview clips."""
        if self._ticks_probed:
            return self._median_ticks
        self._ticks_probed = True
        episodes = self._indexed_episodes()
        if not episodes:
            self._median_ticks = None
            return None
        lengths: list[int] = []
        visited: set[Path] = set()
        for stream_map in episodes:
            head_file = stream_map.get("head")
            if head_file is None or head_file in visited:
                continue
            visited.add(head_file)
            total = _count_clip_frames(head_file)
            if total is not None and total > 0:
                lengths.append(int(total))
        if not lengths:
            self._median_ticks = None
            return None
        lengths.sort()
        center = len(lengths) // 2
        self._median_ticks = (
            lengths[center]
            if len(lengths) % 2 == 1
            else int(round(0.5 * (lengths[center - 1] + lengths[center])))
        )
        return self._median_ticks

    def inspect_reference(self, out_dir: Path, *, episode_idx: int = 0) -> tuple[dict[str, Any], list[Path]]:
        """Render timeline, wrist-contact, and invariant goal summary cards for one clip."""
        primary = self._fetch_clip(episode_idx)
        if primary is None:
            return {"status": "unavailable", "reason": "no reference preview RGB mp4 found"}, []
        dest_dir = Path(out_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        emitted: list[Path] = []
        head_seq = primary.frames["head"]
        denom = max(1, len(head_seq) - 1)

        timeline_tiles = [
            _render_captioned_tile(head_seq[fi], f"head t={100.0 * fi / denom:.0f}%", _TILE_COMPACT)
            for fi in primary.keyframes
        ]
        timeline_path = dest_dir / f"demo_ep{episode_idx}_timeline.jpg"
        _pack_contact_sheet(timeline_tiles, columns=4).save(timeline_path, format="JPEG", quality=90)
        emitted.append(timeline_path)

        events = [
            ev
            for ev in (primary.blueprint.get("contact_events") or [])
            if f"{ev['arm']}_wrist" in primary.frames
        ]
        if len(events) > 8:
            picks = np.linspace(0, len(events) - 1, 8).round().astype(int).tolist()
            selected_events = [events[p] for p in picks]
        else:
            selected_events = list(events)
        wrist_tiles = [
            _render_captioned_tile(
                primary.frames[f"{ev['arm']}_wrist"][
                    max(0, min(denom, int(ev["frame_idx"]) - (1 if ev["kind"] == "grasp" else 0)))
                ],
                f"{ev['arm'][0].upper()}-wrist {ev['kind']} t={ev['pct']:.0f}%",
                _TILE_COMPACT,
            )
            for ev in selected_events
        ]
        _fill_wrist_tiles(primary, selected_events, wrist_tiles)
        if wrist_tiles:
            contacts_path = dest_dir / f"demo_ep{episode_idx}_contacts.jpg"
            _pack_contact_sheet(wrist_tiles[:8], columns=4).save(contacts_path, format="JPEG", quality=90)
            emitted.append(contacts_path)

        episodes = self._indexed_episodes()
        secondary = self._fetch_clip(1) if episode_idx == 0 and len(episodes) > 1 else None
        invariants_path = dest_dir / f"demo_ep{episode_idx}_invariants.jpg"
        _pack_contact_sheet(_compose_invariant_tiles(primary, secondary), columns=3).save(
            invariants_path, format="JPEG", quality=92
        )
        emitted.append(invariants_path)

        summary = {
            "status": "ok",
            "episode_idx": episode_idx,
            "episodes_available": len(episodes),
            "cameras": sorted(primary.frames.keys()),
            "skill_blueprint": primary.blueprint,
            "cards": [path.name for path in emitted],
            "guidance": (
                "Use sample_reference_window to zoom intermediate windows, compare_reference_frame to check "
                "mid-run posture, and verify_goal_visual prior to home_arms and complete_episode."
            ),
        }
        return summary, emitted

    def scrub_reference(
        self,
        out_dir: Path,
        start_pct: float,
        end_pct: float,
        *,
        camera: str = "auto",
        episode_idx: int = 0,
        num_frames: int = 6,
    ) -> tuple[dict[str, Any], list[Path]]:
        """Save a grid of evenly spaced preview frames spanning [start_pct, end_pct]."""
        clip = self._fetch_clip(episode_idx)
        if clip is None:
            return {"status": "unavailable", "reason": "no reference episode loaded"}, []
        lo_pct = float(np.clip(start_pct, 0.0, 100.0))
        hi_pct = float(np.clip(end_pct, lo_pct, 100.0))
        stream_name = camera if camera in clip.frames else "head"
        seq = clip.frames[stream_name]
        denom = max(1, len(seq) - 1)
        idx_lo = int(round((lo_pct / 100.0) * denom))
        idx_hi = max(idx_lo, int(round((hi_pct / 100.0) * denom)))
        slots = max(1, min(int(num_frames), 8))
        indices = np.linspace(idx_lo, idx_hi, slots).round().astype(int).tolist()

        dest_dir = Path(out_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        tiles = [
            _render_captioned_tile(seq[pos], f"{stream_name} t={100.0 * pos / denom:.1f}%", _TILE_COMPACT)
            for pos in indices
        ]
        card_path = dest_dir / f"demo_zoom_{stream_name}_{int(lo_pct)}_{int(hi_pct)}.jpg"
        _pack_contact_sheet(tiles, columns=3).save(card_path, format="JPEG", quality=92)
        return {
            "status": "ok",
            "episode_idx": episode_idx,
            "camera": stream_name,
            "start_pct": lo_pct,
            "end_pct": hi_pct,
            "frames_pct": [round(100.0 * pos / denom, 1) for pos in indices],
        }, [card_path]

    def verify_goal_visual(
        self,
        obs: Observation,
        out_dir: Path,
        *,
        focus_camera: str = "head",
        crop_xyxy: Optional[Sequence[int]] = None,
        initial_head_rgb: Optional[np.ndarray] = None,
        initial_wrist_rgbs: Optional[Mapping[str, np.ndarray]] = None,
        live_elevated_mask: Optional[np.ndarray] = None,
    ) -> tuple[dict[str, Any], list[Path]]:
        """Build full and zoomed comparison plates between live views and terminal clip frames."""
        ep_a = self._fetch_clip(0)
        ep_b = self._fetch_clip(1) if len(self._indexed_episodes()) > 1 else None
        dest_dir = Path(out_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        live_head = obs.cameras["head"].rgb
        cards: list[Image.Image] = [_render_captioned_tile(live_head, f"LIVE HEAD FULL (tick={obs.tick})", _TILE_COMPARE)]
        if ep_a is not None:
            cards.append(_render_captioned_tile(ep_a.frames["head"][-1], "REFERENCE ep0 GOAL FULL (t=100%)", _TILE_COMPARE))
        else:
            cards.append(_render_captioned_tile(live_head, f"LIVE HEAD REF (tick={obs.tick})", _TILE_COMPARE))

        # Inspect reference clusters first so dual-cluster goals relax the live secondary cutoff.
        ref_rois = _detect_salient_crops(ep_a.frames["head"][-1], ep_a.frames["head"][0], max_clusters=2) if ep_a else []
        sec_ratio = 0.06 if len(ref_rois) > 1 else 0.14

        if crop_xyxy is not None and len(crop_xyxy) == 4 and focus_camera in obs.cameras:
            live_patch, live_rect, zoom_caption = _crop_explicit_box(obs, focus_camera, crop_xyxy)
        else:
            live_rois = _detect_salient_crops(
                live_head,
                initial_head_rgb,
                max_clusters=2,
                elevated_mask=live_elevated_mask,
                min_secondary_ratio=sec_ratio,
            )
            live_patch = _pair_roi_strip(live_rois, _TILE_COMPARE)
            live_rect = live_rois[0][1]
            zoom_caption = (
                f"LIVE DUAL CHANGED ROI (tick={obs.tick})"
                if len(live_rois) > 1
                else f"LIVE CHANGED ROI ZOOM (tick={obs.tick})"
            )
        cards.append(_render_captioned_tile(live_patch, zoom_caption, _TILE_COMPARE))

        ref_rect: Optional[tuple[int, int, int, int]] = None
        if ep_a is not None:
            ref_rect = ref_rois[0][1]
            ref_caption = (
                "REFERENCE ep0 DUAL GOAL ROI (t=100%)"
                if len(ref_rois) > 1
                else "REFERENCE ep0 GOAL ROI ZOOM (t=100%)"
            )
            cards.append(_render_captioned_tile(_pair_roi_strip(ref_rois, _TILE_COMPARE), ref_caption, _TILE_COMPARE))
        elif "right_wrist" in obs.cameras:
            cards.append(
                _render_captioned_tile(
                    obs.cameras["right_wrist"].rgb, f"LIVE RIGHT WRIST (tick={obs.tick})", _TILE_COMPARE
                )
            )

        if ep_b is not None:
            cards.append(_render_captioned_tile(ep_b.frames["head"][-1], "REFERENCE ep1 GOAL FULL (t=100%)", _TILE_COMPARE))
            alt_rois = _detect_salient_crops(ep_b.frames["head"][-1], ep_b.frames["head"][0], max_clusters=2)
            cards.append(
                _render_captioned_tile(
                    _pair_roi_strip(alt_rois, _TILE_COMPARE), "REFERENCE ep1 GOAL ROI ZOOM (t=100%)", _TILE_COMPARE
                )
            )

        goal_path = dest_dir / f"live_vs_demo_goal_t{obs.tick}.jpg"
        _pack_contact_sheet(cards, columns=2).save(goal_path, format="JPEG", quality=92)
        outputs: list[Path] = [goal_path]
        wrist_name: Optional[str] = None
        if ep_a is not None:
            wrist_path = _render_wrist_goal_plate(obs, ep_a, dest_dir, initial_wrist_rgbs)
            if wrist_path is not None:
                outputs.append(wrist_path)
                wrist_name = wrist_path.name

        return {
            "status": "ok",
            "has_demo_goal": ep_a is not None,
            "demo_episodes_shown": (2 if ep_b is not None else (1 if ep_a is not None else 0)),
            "tick": int(obs.tick),
            "plate": goal_path.name,
            "wrist_plate": wrist_name,
            "live_roi_xyxy": list(live_rect),
            "demo_roi_xyxy": None if ref_rect is None else list(ref_rect),
            "guidance": (
                "Inspect the magnified crops and paired wrist panels against the ending clip frame. "
                "Verify seating depth, 3D pose, facing direction, actuator state, counts, stability, and "
                "jaw clearance; repair issues via run_code, then execute home_arms and complete_episode."
            ),
        }, outputs

    def compare_reference_frame(
        self,
        obs: Observation,
        out_dir: Path,
        *,
        pct: float = 50.0,
        focus_camera: str = "head",
        episode_idx: int = 0,
        initial_head_rgb: Optional[np.ndarray] = None,
    ) -> tuple[dict[str, Any], list[Path]]:
        """Pair a live camera view with the reference clip frame at ``pct`` progress."""
        clip = self._fetch_clip(int(episode_idx))
        if clip is None:
            return {"status": "unavailable", "reason": "no reference episode loaded"}, []
        dest_dir = Path(out_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        channel = focus_camera if (focus_camera in obs.cameras and focus_camera in clip.frames) else "head"
        seq = clip.frames[channel]
        clamped = float(np.clip(pct, 0.0, 100.0))
        frame_pos = int(round((clamped / 100.0) * (len(seq) - 1)))
        live_img = obs.cameras[channel].rgb
        ref_img = seq[frame_pos]

        tiles = [
            _render_captioned_tile(live_img, f"LIVE {channel} (tick={obs.tick})", _TILE_COMPARE),
            _render_captioned_tile(ref_img, f"REF ep{clip.ep_idx} {channel} (t={clamped:.0f}%)", _TILE_COMPARE),
        ]
        if channel == "head":
            live_rois = _detect_salient_crops(live_img, initial_head_rgb, max_clusters=2)
            ref_rois = _detect_salient_crops(ref_img, seq[0], max_clusters=2)
            tiles.append(
                _render_captioned_tile(_pair_roi_strip(live_rois, _TILE_COMPARE), f"LIVE ROI (tick={obs.tick})", _TILE_COMPARE)
            )
            tiles.append(
                _render_captioned_tile(_pair_roi_strip(ref_rois, _TILE_COMPARE), f"REF ROI (t={clamped:.0f}%)", _TILE_COMPARE)
            )
        plate_path = dest_dir / f"live_vs_demo_p{int(round(clamped))}_t{obs.tick}.jpg"
        _pack_contact_sheet(tiles, columns=2).save(plate_path, format="JPEG", quality=90)
        return {
            "status": "ok",
            "camera": channel,
            "episode_idx": clip.ep_idx,
            "pct": round(clamped, 1),
            "tick": int(obs.tick),
            "plate": plate_path.name,
            "guidance": (
                "Call sample_reference_window for finer frames near this stage; continue with run_code and "
                "verify the final outcome via verify_goal_visual."
            ),
        }, [plate_path]

    # --- private indexing & clip decoding ---

    def _indexed_episodes(self) -> list[dict[str, Path]]:
        if self._episode_index is not None:
            return self._episode_index
        if self.clip_root is None or not self.clip_root.is_dir():
            self._episode_index = []
            return self._episode_index
        self._stem_id, self._episode_index = _discover_preview_episodes(self.clip_root, self.scenario_id)
        return self._episode_index

    def _fetch_clip(self, ep_idx: int) -> Optional[ClipFrames]:
        cached = self._clip_cache.get(ep_idx)
        if cached is not None:
            return cached
        episodes = self._indexed_episodes()
        if not (0 <= ep_idx < len(episodes)):
            return None
        stream_map = episodes[ep_idx]
        head_file = stream_map.get("head")
        if head_file is None:
            return None
        head_frames, total_count = _read_subsampled_rgb(head_file, max_frames=240)
        if not head_frames:
            return None
        target_len = len(head_frames)
        streams: dict[str, list[np.ndarray]] = {"head": head_frames}
        for channel in _WRIST_CHANNELS:
            mp4 = stream_map.get(channel)
            if mp4 is None:
                continue
            raw_frames, _ = _read_subsampled_rgb(mp4, max_frames=240)
            if raw_frames:
                remap = np.linspace(0, len(raw_frames) - 1, target_len).round().astype(int)
                streams[channel] = [raw_frames[int(idx)] for idx in remap]
        decoded = _summarize_clip(ep_idx, streams, total_count)
        self._clip_cache[ep_idx] = decoded
        return decoded
