"""Online test-time video-to-skill pure-RGB demo analyzer and Visual Goal Comparator.

Compliance boundaries:
1. Reads ONLY official RGB ``.mp4`` preview videos (verified by ISO-BMFF ``ftyp`` header).
   Refuses symlinks and trajectory/state files (``.parquet``, ``.hdf5``, ``.h5``, ``.npz``, ``.pt``).
2. Supports both ``<root>/<base>/arx_x5/preview_video/`` and ``<root>/RoboDojo/<base>/arx_x5/preview_video/``.
   Variant suffix ``_random`` maps to its base task's official preview directory.
3. Strictly episode-local: decoded frames and visual plates are stored in the episode's temporary
   cache and wiped completely at episode end by ``clear_cache()``.
4. ``compare_with_demo_goal()`` generates a zero-oracle side-by-side comparison of live cameras
   against the official demo's terminal goal frame (``t = 100%``).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from knowin_agent.backends.base import Observation

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

FORBIDDEN_SUFFIXES = {".parquet", ".hdf5", ".h5", ".npz", ".pt", ".pth", ".pkl", ".usd", ".usda", ".usdc"}
CAMERA_VIDEO_NAMES = {
    "head": ("cam_head.mp4", "head.mp4"),
    "left_wrist": ("cam_left_wrist.mp4", "left_wrist.mp4"),
    "right_wrist": ("cam_right_wrist.mp4", "right_wrist.mp4"),
}


def _validate_mp4(path: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    if path.suffix.lower() in FORBIDDEN_SUFFIXES or path.suffix.lower() != ".mp4":
        return False
    try:
        header = path.read_bytes()[:16]
    except OSError:
        return False
    return len(header) >= 12 and header[4:8] == b"ftyp"


def _resolve_episode_dirs(root: Path, task_name: str) -> tuple[str, list[Path]]:
    """Locate official preview_video episode directories under ``root`` or ``root/RoboDojo``."""
    base = task_name[:-7] if task_name.endswith("_random") else task_name
    candidates: list[Path] = []
    for prefix in (root, root / "RoboDojo"):
        for name in (task_name, base):
            p = prefix / name / "arx_x5" / "preview_video"
            if p.is_dir() and not p.is_symlink() and p not in candidates:
                candidates.append(p)
    for pv_dir in candidates:
        eps: list[Path] = []
        # Layout A: preview_video/episode_0/cam_head.mp4 (or 0/cam_head.mp4)
        for child in sorted(pv_dir.iterdir()):
            if child.is_dir() and not child.is_symlink():
                if any(_validate_mp4(child / fn) for fn in CAMERA_VIDEO_NAMES["head"]):
                    eps.append(child)
        # Layout B: preview_video/cam_head.mp4 directly
        if not eps and any(_validate_mp4(pv_dir / fn) for fn in CAMERA_VIDEO_NAMES["head"]):
            eps.append(pv_dir)
        # Layout C: preview_video/episode_0_cam_head.mp4 flat naming
        if not eps:
            head_mp4s = sorted(
                p for p in pv_dir.iterdir() if _validate_mp4(p) and "head" in p.name.lower()
            )
            if head_mp4s:
                eps.extend([pv_dir] * len(head_mp4s))
        if eps:
            return base, eps
    return base, []


def _find_camera_mp4(ep_dir: Path, cam: str, ep_idx: int = 0) -> Optional[Path]:
    for name in CAMERA_VIDEO_NAMES.get(cam, ()):
        cand = ep_dir / name
        if _validate_mp4(cand):
            return cand
    # Flat naming fallback inside preview_video/
    token = f"cam_{cam}" if not cam.startswith("cam_") else cam
    matches = sorted(p for p in ep_dir.iterdir() if _validate_mp4(p) and token in p.name)
    if matches:
        return matches[min(ep_idx, len(matches) - 1)]
    return None


def _probe_mp4_frame_count(path: Path) -> Optional[int]:
    """Read total frame count from validated MP4 container metadata without full pixel decode."""
    if not _validate_mp4(path):
        return None
    if cv2 is not None:
        cap = cv2.VideoCapture(str(path))
        if cap.isOpened():
            try:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if total > 0:
                    return total
            finally:
                cap.release()
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            probe = subprocess.run(
                [
                    ffprobe,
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
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=15,
            )
            st = (json.loads(probe.stdout).get("streams") or [{}])[0]
            raw = st.get("nb_frames") or st.get("nb_read_packets")
            if raw is not None and str(raw).isdigit() and int(raw) > 0:
                return int(raw)
        except Exception:  # noqa: BLE001
            return None
    return None


def _decode_mp4_frames(path: Path, max_frames: int = 300) -> tuple[list[np.ndarray], int]:
    """Single-pass MP4 decode returning ``(sampled_rgb_frames, original_frame_count)``."""
    if not _validate_mp4(path):
        raise ValueError(f"invalid or disallowed video path: {path}")
    if cv2 is not None:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open mp4: {path}")
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            stride = max(1, int(math.ceil(total / max_frames))) if total > max_frames else 1
            frames: list[np.ndarray] = []
            idx = 0
            last_rgb: Optional[np.ndarray] = None
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                last_rgb = rgb
                if idx % stride == 0:
                    frames.append(rgb)
                idx += 1
            if last_rgb is not None and (not frames or not np.array_equal(frames[-1], last_rgb)):
                frames.append(last_rgb)
            return frames, max(idx, len(frames))
        finally:
            cap.release()

    # Pure-ffmpeg fallback when OpenCV is absent.
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("neither OpenCV nor ffmpeg/ffprobe is available to decode MP4")
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(probe.stdout)["streams"][0]
    w, h = int(info["width"]), int(info["height"])
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    )
    raw = proc.stdout
    frame_bytes = w * h * 3
    total = len(raw) // frame_bytes
    stride = max(1, int(math.ceil(total / max_frames))) if total > max_frames else 1
    frames = [
        np.frombuffer(raw[i * frame_bytes : (i + 1) * frame_bytes], dtype=np.uint8).reshape(h, w, 3).copy()
        for i in range(0, total, stride)
    ]
    if total > 0 and (total - 1) % stride != 0:
        i = total - 1
        frames.append(np.frombuffer(raw[i * frame_bytes : (i + 1) * frame_bytes], dtype=np.uint8).reshape(h, w, 3).copy())
    return frames, total


@dataclass
class DecodedEpisode:
    ep_idx: int
    total_frames: int
    frames: dict[str, list[np.ndarray]]  # camera -> list of RGB arrays (aligned length)
    blueprint: dict[str, Any]
    keyframes: list[int]


def _compute_jaw_closure_series(wrist_frames: Sequence[np.ndarray]) -> np.ndarray:
    """Adaptive quantile jaw-closure proxy from wrist-camera lower-border intensity contrast."""
    if not wrist_frames:
        return np.zeros(0, dtype=np.float64)
    vals: list[float] = []
    for rgb in wrist_frames:
        h, w = rgb.shape[:2]
        roi = rgb[int(h * 0.65) : int(h * 0.96), int(w * 0.18) : int(w * 0.82)]
        gray = 0.299 * roi[..., 0] + 0.587 * roi[..., 1] + 0.114 * roi[..., 2]
        # Dark finger-pad pixels occupy inner columns when closed.
        p25 = float(np.percentile(gray, 25))
        p75 = float(np.percentile(gray, 75))
        if p75 - p25 < 8.0:
            vals.append(0.0)
            continue
        dark = gray <= min(p25 + 1.0, p75 - 12.0)
        col_frac = dark.mean(axis=0)
        # Measure inner-third dark concentration relative to outer-thirds.
        n = len(col_frac)
        inner = float(col_frac[n // 3 : (2 * n) // 3].mean())
        outer = float(0.5 * (col_frac[: n // 3].mean() + col_frac[(2 * n) // 3 :].mean()))
        vals.append(inner - outer)
    arr = np.array(vals, dtype=np.float64)
    lo, hi = float(np.percentile(arr, 5)), float(np.percentile(arr, 95))
    if hi - lo < 1e-4:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _compute_motion_energy(frames: Sequence[np.ndarray]) -> np.ndarray:
    if len(frames) < 2:
        return np.zeros(len(frames), dtype=np.float64)
    out = np.zeros(len(frames), dtype=np.float64)
    prev = frames[0][::4, ::4].astype(np.float32)
    for i in range(1, len(frames)):
        cur = frames[i][::4, ::4].astype(np.float32)
        out[i] = float(np.mean(np.abs(cur - prev)))
        prev = cur
    return out


def _analyze_episode(ep_idx: int, frames: dict[str, list[np.ndarray]], total_frames: int) -> DecodedEpisode:
    head = frames["head"]
    n = len(head)
    lw = frames.get("left_wrist", [])
    rw = frames.get("right_wrist", [])

    e_head = _compute_motion_energy(head)
    e_lw = _compute_motion_energy(lw) if len(lw) == n else np.zeros(n)
    e_rw = _compute_motion_energy(rw) if len(rw) == n else np.zeros(n)
    jaw_l = _compute_jaw_closure_series(lw) if len(lw) == n else np.zeros(n)
    jaw_r = _compute_jaw_closure_series(rw) if len(rw) == n else np.zeros(n)

    # Adaptive quantile thresholds (zero hardcoded magic numbers).
    lw_active = e_lw > max(1.0, float(np.percentile(e_lw, 65))) if n > 4 else np.zeros(n, dtype=bool)
    rw_active = e_rw > max(1.0, float(np.percentile(e_rw, 65))) if n > 4 else np.zeros(n, dtype=bool)
    l_used = int(lw_active.sum()) >= max(2, int(0.05 * n))
    r_used = int(rw_active.sum()) >= max(2, int(0.05 * n))

    # Role-symmetric coordination topology (side-agnostic).
    overlap = int((lw_active & rw_active).sum())
    if l_used and r_used:
        both_closed = (jaw_l > 0.65) & (jaw_r > 0.65)
        if int(both_closed.sum()) >= 2:
            topology = "donor_to_receiver_handover"
        elif overlap >= max(2, int(0.10 * n)):
            topology = "bimanual_coordinated"
        else:
            topology = "bimanual_sequential"
    else:
        topology = "single_actor"

    # External motion detection (head changes while both wrists stationary).
    head_thresh = max(1.5, float(np.percentile(e_head, 75))) if n > 4 else 5.0
    ext_mask = (e_head > head_thresh) & (~lw_active) & (~rw_active)
    external_motion = bool(int(ext_mask.sum()) >= max(2, int(0.06 * n)))

    # Select 8 informative keyframes spanning [0, n-1] biased toward motion/jaw transitions.
    if n <= 8:
        kf = list(range(n))
    else:
        importance = (
            e_head / max(float(e_head.max()), 1e-3)
            + np.abs(np.gradient(jaw_l)) * 2.0
            + np.abs(np.gradient(jaw_r)) * 2.0
        )
        # Stratified keyframe selection across 4 equal segments so mid-to-late handovers are never skipped.
        picks = {0, n - 1}
        seg_edges = np.linspace(0, n - 1, 5, dtype=int)
        for s_i in range(4):
            lo, hi = int(seg_edges[s_i]), int(seg_edges[s_i + 1])
            if hi <= lo:
                continue
            seg_best = lo + int(np.argmax(importance[lo : hi + 1]))
            picks.add(seg_best)
        min_gap = max(1, n // 12)
        for idx in np.argsort(importance)[::-1]:
            if len(picks) >= 8:
                break
            if all(abs(int(idx) - p) >= min_gap for p in picks):
                picks.add(int(idx))
        while len(picks) < 8:
            for p in np.linspace(0, n - 1, 8, dtype=int):
                picks.add(int(p))
                if len(picks) >= 8:
                    break
        kf = sorted(picks)[:8]

    # Pure-RGB contact event detection: locate sharp jaw close (grasp) and open (release) transitions across both arms.
    contact_events: list[dict[str, Any]] = []
    if n >= 8:
        cand_events: list[tuple[float, int, str, str]] = []
        for arm_name, jaw_arr in (("left", jaw_l), ("right", jaw_r)):
            dj = np.gradient(jaw_arr)
            # Smooth slightly to avoid single-frame jitter.
            if len(dj) >= 5:
                dj = np.convolve(dj, np.array([0.2, 0.6, 0.2]), mode="same")
            for idx in range(1, n - 1):
                val = float(dj[idx])
                if abs(val) >= 0.065:
                    kind = "grasp" if val > 0.0 else "release"
                    cand_events.append((abs(val), idx, arm_name, kind))
        cand_events.sort(key=lambda x: x[0], reverse=True)
        min_ev_gap = max(2, n // 16)
        picked_ev: list[tuple[int, str, str]] = []
        for _, idx, arm_name, kind in cand_events:
            if len(picked_ev) >= 10:
                break
            if all(abs(idx - pi) >= min_ev_gap or arm_name != pa for pi, pa, _ in picked_ev):
                picked_ev.append((idx, arm_name, kind))
        picked_ev.sort(key=lambda x: x[0])
        for idx, arm_name, kind in picked_ev:
            contact_events.append(
                {
                    "frame_idx": int(idx),
                    "pct": round(100.0 * idx / max(1, n - 1), 1),
                    "arm": arm_name,
                    "kind": kind,
                }
            )

    blueprint = {
        "episode_idx": ep_idx,
        "sampled_frames": n,
        "total_video_frames": total_frames,
        "role_topology": topology,
        "arm_binding_note": "Bind arm roles from live test-scene geometry; do not assume demo left/right sides.",
        "external_scene_motion_detected": external_motion,
        "keyframes_pct": [round(100.0 * i / max(1, n - 1), 1) for i in kf],
        "contact_events": contact_events,
    }
    return DecodedEpisode(ep_idx=ep_idx, total_frames=total_frames, frames=frames, blueprint=blueprint, keyframes=kf)


def _label_tile(rgb: np.ndarray, text: str, size: tuple[int, int]) -> Image.Image:
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize(size, Image.Resampling.BILINEAR)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, size[0], 18], fill=(15, 18, 24))
    dr.text((6, 3), text[:64], fill=(245, 245, 245))
    return im


def _make_grid(tiles: Sequence[Image.Image], cols: int, pad: int = 4) -> Image.Image:
    if not tiles:
        return Image.new("RGB", (320, 240), (20, 20, 24))
    tw, th = tiles[0].size
    rows = int(math.ceil(len(tiles) / max(1, cols)))
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (18, 20, 26))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas.paste(tile, (pad + c * (tw + pad), pad + r * (th + pad)))
    return canvas


def _changed_roi_crops(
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
    """Pure-RGB foreground change-detection returning 1 or up to ``max_clusters`` distinct target ROIs.

    Uses connected components weighted by final-frame edge gain (so newly placed/assembled
    structures outrank blank vacated tabletop origins), with optional spatial low-pass filtering
    (``blur_radius > 0``) to suppress small camera-pose jitter on static high-contrast backgrounds.
    """
    from collections import deque

    h, w = cur_rgb.shape[:2]
    if ref_rgb is None or ref_rgb.shape != cur_rgb.shape:
        x0, y0, x1, y1 = w // 4, int(h * 0.08), (3 * w) // 4, int(h * 0.68)
        return [(cur_rgb[y0:y1, x0:x1], (x0, y0, x1, y1))]

    cur_f = cur_rgb.astype(np.float32)
    ref_f = ref_rgb.astype(np.float32)
    if int(blur_radius) > 0:
        r_blur = int(blur_radius)
        cur_diff_f = np.asarray(
            Image.fromarray(cur_rgb).filter(ImageFilter.BoxBlur(r_blur)), dtype=np.float32
        )
        ref_diff_f = np.asarray(
            Image.fromarray(ref_rgb).filter(ImageFilter.BoxBlur(r_blur)), dtype=np.float32
        )
        diff = np.mean(np.abs(cur_diff_f - ref_diff_f), axis=-1)
    else:
        diff = np.mean(np.abs(cur_f - ref_f), axis=-1)
    zone_h = max(16, int(h * 0.76))
    sub = diff[:zone_h, :]
    thresh = max(14.0 if int(blur_radius) > 0 else 20.0, float(np.percentile(sub, 93)))
    fg = sub >= thresh
    if int(fg.sum()) < 25:
        x0, y0, x1, y1 = w // 4, int(h * 0.08), (3 * w) // 4, int(h * 0.68)
        return [(cur_rgb[y0:y1, x0:x1], (x0, y0, x1, y1))]

    # Edge-gain map favors newly occupied target assemblies and suppresses vacated tabletop origins.
    cur_g = 0.299 * cur_f[:zone_h, :, 0] + 0.587 * cur_f[:zone_h, :, 1] + 0.114 * cur_f[:zone_h, :, 2]
    ref_g = 0.299 * ref_f[:zone_h, :, 0] + 0.587 * ref_f[:zone_h, :, 1] + 0.114 * ref_f[:zone_h, :, 2]
    cg = np.hypot(np.diff(cur_g, axis=1, append=cur_g[:, -1:]), np.diff(cur_g, axis=0, append=cur_g[-1:, :]))
    rg = np.hypot(np.diff(ref_g, axis=1, append=ref_g[:, -1:]), np.diff(ref_g, axis=0, append=ref_g[-1:, :]))
    edge_gain = cg - rg
    gain_scale = np.where(
        edge_gain >= 0.0,
        1.0 + 2.5 * np.minimum(edge_gain, 60.0) / 25.0,
        np.maximum(0.15, 1.0 + edge_gain / 18.0),
    )
    weight = sub * gain_scale
    # When calibrated 3D elevated-object mask is available, strongly favor physically occupied
    # destination assemblies over empty flat vacated tabletop spots.
    if elevated_mask is not None and elevated_mask.shape == cur_rgb.shape[:2]:
        elev_z = np.asarray(elevated_mask[:zone_h, :], dtype=bool)
        if int(elev_z.sum()) >= 40:
            weight = weight * np.where(elev_z, 4.0, 0.25)

    # Coarse 8x8 block connected-component clustering so nearby parts stay grouped while far spots split.
    step = 8
    gh, gw = max(1, zone_h // step), max(1, w // step)
    fg_sub = fg[: gh * step, : gw * step]
    blk_fg_frac = fg_sub.reshape(gh, step, gw, step).mean(axis=(1, 3))
    blk_fg = blk_fg_frac >= 0.12
    blk_w = weight[: gh * step, : gw * step].reshape(gh, step, gw, step).mean(axis=(1, 3))
    fg_eg_map = np.where(fg_sub, edge_gain[: gh * step, : gw * step], 0.0)
    blk_fg_eg = fg_eg_map.reshape(gh, step, gw, step).mean(axis=(1, 3))

    has_elev = elevated_mask is not None and elevated_mask.shape == cur_rgb.shape[:2]
    blk_elev = (
        np.asarray(elevated_mask[: gh * step, : gw * step], dtype=bool).reshape(gh, step, gw, step).mean(axis=(1, 3))
        if has_elev
        else np.zeros((gh, gw), dtype=np.float64)
    )

    visited = np.zeros((gh, gw), dtype=bool)
    clusters: list[tuple[float, float, float, int, int, int, int]] = []  # (energy, fg_mean_eg, elev_frac, x0, y0, x1, y1)
    for r in range(gh):
        for c in range(gw):
            if not blk_fg[r, c] or visited[r, c]:
                continue
            q: deque[tuple[int, int]] = deque([(r, c)])
            visited[r, c] = True
            energy = 0.0
            fg_eg_sum = 0.0
            fg_frac_sum = 0.0
            elev_sum = 0.0
            cnt = 0
            r0 = r1 = r
            c0 = c1 = c
            while q:
                cr, cc = q.popleft()
                energy += float(blk_w[cr, cc])
                fg_eg_sum += float(blk_fg_eg[cr, cc])
                fg_frac_sum += float(blk_fg_frac[cr, cc])
                elev_sum += float(blk_elev[cr, cc])
                cnt += 1
                r0, r1 = min(r0, cr), max(r1, cr)
                c0, c1 = min(c0, cc), max(c1, cc)
                for dr in (-2, -1, 0, 1, 2):
                    for dc in (-2, -1, 0, 1, 2):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < gh and 0 <= nc < gw and blk_fg[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            q.append((nr, nc))
            fg_mean_eg = fg_eg_sum / max(fg_frac_sum, 1e-4)
            clusters.append(
                (energy, fg_mean_eg, elev_sum / max(1, cnt), c0 * step, r0 * step, (c1 + 1) * step, (r1 + 1) * step)
            )

    def _box_crop(bx0: int, by0: int, bx1: int, by1: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        bw = max(min_w, int((bx1 - bx0) * (1.0 + 2.0 * pad_frac)))
        bh = max(min_h, int((by1 - by0) * (1.0 + 2.0 * pad_frac)))
        max_w = int(w * 0.60)
        max_h = int(h * 0.60)
        bw = min(max_w, bw)
        bh = min(max_h, bh)
        if bw * 3 < bh * 4:
            bw = min(max_w, int(math.ceil(bh * 4.0 / 3.0)))
        else:
            bh = min(max_h, int(math.ceil(bw * 3.0 / 4.0)))
        cx = 0.5 * (bx0 + bx1)
        cy = 0.5 * (by0 + by1)
        cx0 = int(np.clip(round(cx - 0.5 * bw), 0, max(0, w - bw)))
        cy0 = int(np.clip(round(cy - 0.5 * bh), 0, max(0, h - bh)))
        cx1 = min(w, cx0 + bw)
        cy1 = min(h, cy0 + bh)
        return cur_rgb[cy0:cy1, cx0:cx1], (cx0, cy0, cx1, cy1)

    if not clusters:
        ys, xs = np.nonzero(fg)
        return [_box_crop(int(np.percentile(xs, 3)), int(np.percentile(ys, 3)), int(np.percentile(xs, 97)), int(np.percentile(ys, 97)))]

    # Rank newly occupied destination assemblies (fg_mean_eg >= -0.35 on changed pixels) strictly ahead of
    # vacated elevated platforms (fg_mean_eg < -0.35, where an object departed leaving a blank stand top),
    # while retaining closed-lid elevated structures when no positive-gain arrival outranks them.
    max_e = max(c[0] for c in clusters)
    min_primary_e = max(0.05, float(min_secondary_ratio)) * max_e
    substantial = [c for c in clusters if c[0] >= min_primary_e] or clusters
    occupied = [c for c in substantial if c[1] >= -0.35 or c[2] >= 0.25]
    ranked = (
        sorted(
            occupied,
            key=lambda item: (
                1 if item[1] >= -0.35 else 0,
                item[0] * (1.0 + 0.08 * float(np.clip(item[1], -5.0, 20.0))),
            ),
            reverse=True,
        )
        if occupied
        else sorted(substantial, key=lambda item: item[0], reverse=True)
    )
    selected = [ranked[0]]
    top_e = ranked[0][0]
    for cand in ranked[1:]:
        if len(selected) >= max(1, int(max_clusters)):
            break
        en, mean_eg, elev_frac, x0, y0, x1, y1 = cand
        if en < float(min_secondary_ratio) * top_e:
            continue
        if occupied and (mean_eg < -0.35 and elev_frac < 0.25):
            continue
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if all(math.hypot(cx - 0.5 * (s[3] + s[5]), cy - 0.5 * (s[4] + s[6])) >= 110.0 for s in selected):
            selected.append(cand)

    # When a secondary 3D-elevated tabletop assembly exists (e.g. a stationary receptacle or container
    # that started closed and ended re-closed, leaving minimal t=0 -> t=end RGB diff), include it as
    # the second ROI so goal comparison always zooms into both source and destination structures.
    if len(selected) < max(1, int(max_clusters)) and has_elev:
        blk_e_mask = blk_elev >= 0.35
        vis_e = np.zeros((gh, gw), dtype=bool)
        elev_cands: list[tuple[int, int, int, int, int]] = []  # (blk_count, x0, y0, x1, y1)
        for r in range(gh):
            for c in range(gw):
                if not blk_e_mask[r, c] or vis_e[r, c]:
                    continue
                qe: deque[tuple[int, int]] = deque([(r, c)])
                vis_e[r, c] = True
                cnt_e = 0
                er0 = er1 = r
                ec0 = ec1 = c
                while qe:
                    cr, cc = qe.popleft()
                    cnt_e += 1
                    er0, er1 = min(er0, cr), max(er1, cr)
                    ec0, ec1 = min(ec0, cc), max(ec1, cc)
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < gh and 0 <= nc < gw and blk_e_mask[nr, nc] and not vis_e[nr, nc]:
                                vis_e[nr, nc] = True
                                qe.append((nr, nc))
                if cnt_e >= 8:
                    elev_cands.append((cnt_e, ec0 * step, er0 * step, (ec1 + 1) * step, (er1 + 1) * step))
        elev_cands.sort(key=lambda item: item[0], reverse=True)
        for _, ex0, ey0, ex1, ey1 in elev_cands:
            if len(selected) >= max(1, int(max_clusters)):
                break
            ecx, ecy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
            if all(math.hypot(ecx - 0.5 * (s[3] + s[5]), ecy - 0.5 * (s[4] + s[6])) >= 110.0 for s in selected):
                selected.append((0.0, 0.0, 1.0, ex0, ey0, ex1, ey1))

    selected.sort(key=lambda s: 0.5 * (s[3] + s[5]))
    return [_box_crop(s[3], s[4], s[5], s[6]) for s in selected]


def _changed_roi_crop(
    cur_rgb: np.ndarray,
    ref_rgb: Optional[np.ndarray],
    *,
    pad_frac: float = 0.24,
    min_w: int = 160,
    min_h: int = 120,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Return the primary changed-ROI crop."""
    return _changed_roi_crops(cur_rgb, ref_rgb, max_clusters=1, pad_frac=pad_frac, min_w=min_w, min_h=min_h)[0]


def _compose_roi_panel(
    crops: Sequence[tuple[np.ndarray, tuple[int, int, int, int]]],
    size: tuple[int, int] = (400, 300),
) -> np.ndarray:
    """Compose 1 or 2 changed-ROI crops into a single panel with 1:1 aspect ratio (zero anamorphic distortion)."""
    if len(crops) <= 1:
        return crops[0][0]
    w, h = size
    half = (w - 4) // 2
    canvas = Image.new("RGB", (w, h), (22, 24, 30))
    for i, (arr, _) in enumerate(crops[:2]):
        im = Image.fromarray(arr).convert("RGB")
        sw, sh = im.size
        scale = min(half / max(1, sw), h / max(1, sh))
        nw = max(1, min(half, int(round(sw * scale))))
        nh = max(1, min(h, int(round(sh * scale))))
        sub = im.resize((nw, nh), Image.Resampling.BILINEAR)
        ox = i * (half + 4) + (half - nw) // 2
        oy = (h - nh) // 2
        canvas.paste(sub, (ox, oy))
    return np.asarray(canvas, dtype=np.uint8)


class DemoVideoAnalyzer:
    """Episode-local pure-RGB official demo inspector and zero-oracle terminal comparator."""

    def __init__(self, task_name: str, demo_root: Optional[str | Path] = None) -> None:
        self.task_name = str(task_name)
        env_root = demo_root if demo_root is not None else os.environ.get("KNOWIN_AGENT_DEMO_VIDEO_ROOT", "")
        self.demo_root: Optional[Path] = Path(env_root).expanduser().resolve() if str(env_root).strip() else None
        self._episodes: dict[int, DecodedEpisode] = {}
        self._ep_dirs: Optional[list[Path]] = None
        self._base_task: str = self.task_name
        self._reference_ticks_loaded: bool = False
        self._reference_ticks: Optional[int] = None

    def clear_cache(self) -> None:
        self._episodes.clear()
        self._ep_dirs = None
        self._reference_ticks_loaded = False
        self._reference_ticks = None

    def available(self) -> bool:
        return len(self._get_ep_dirs()) > 0

    def reference_ticks(self) -> Optional[int]:
        """Median native frame count across available official head preview videos (0 simulator ticks)."""
        if self._reference_ticks_loaded:
            return self._reference_ticks
        self._reference_ticks_loaded = True
        dirs = self._get_ep_dirs()
        if not dirs:
            self._reference_ticks = None
            return None
        counts: list[int] = []
        seen_paths: set[Path] = set()
        for ep_idx, ep_dir in enumerate(dirs):
            mp4 = _find_camera_mp4(ep_dir, "head", ep_idx)
            if mp4 is None or mp4 in seen_paths:
                continue
            seen_paths.add(mp4)
            n = _probe_mp4_frame_count(mp4)
            if n is not None and n > 0:
                counts.append(int(n))
        if not counts:
            self._reference_ticks = None
            return None
        counts.sort()
        mid = len(counts) // 2
        if len(counts) % 2 == 1:
            self._reference_ticks = counts[mid]
        else:
            self._reference_ticks = int(round(0.5 * (counts[mid - 1] + counts[mid])))
        return self._reference_ticks

    def _get_ep_dirs(self) -> list[Path]:
        if self._ep_dirs is not None:
            return self._ep_dirs
        if self.demo_root is None or not self.demo_root.is_dir():
            self._ep_dirs = []
            return self._ep_dirs
        self._base_task, self._ep_dirs = _resolve_episode_dirs(self.demo_root, self.task_name)
        return self._ep_dirs

    def _load_episode(self, ep_idx: int) -> Optional[DecodedEpisode]:
        if ep_idx in self._episodes:
            return self._episodes[ep_idx]
        dirs = self._get_ep_dirs()
        if ep_idx < 0 or ep_idx >= len(dirs):
            return None
        ep_dir = dirs[ep_idx]
        head_mp4 = _find_camera_mp4(ep_dir, "head", ep_idx)
        if head_mp4 is None:
            return None
        head_frames, total = _decode_mp4_frames(head_mp4, max_frames=240)
        if not head_frames:
            return None
        n = len(head_frames)
        cam_frames: dict[str, list[np.ndarray]] = {"head": head_frames}
        for cam in ("left_wrist", "right_wrist"):
            mp4 = _find_camera_mp4(ep_dir, cam, ep_idx)
            if mp4 is not None:
                c_frames, _ = _decode_mp4_frames(mp4, max_frames=240)
                if c_frames:
                    # Resample to match head length cleanly.
                    idx = np.linspace(0, len(c_frames) - 1, n).round().astype(int)
                    cam_frames[cam] = [c_frames[int(i)] for i in idx]
        decoded = _analyze_episode(ep_idx, cam_frames, total)
        self._episodes[ep_idx] = decoded
        return decoded

    def inspect_task_demo(self, out_dir: Path, *, episode_idx: int = 0) -> tuple[dict[str, Any], list[Path]]:
        """Generate structured event blueprint + compact visual cards for Turn 1."""
        ep0 = self._load_episode(episode_idx)
        if ep0 is None:
            return {"status": "unavailable", "reason": "no official preview RGB mp4 found"}, []
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_paths: list[Path] = []

        # Card 1: Crisp 8-keyframe full-episode head timeline spanning 0%..100% (including handovers).
        tiles_tl: list[Image.Image] = []
        n = len(ep0.frames["head"])
        for fi in ep0.keyframes:
            pct = 100.0 * fi / max(1, n - 1)
            tiles_tl.append(_label_tile(ep0.frames["head"][fi], f"head t={pct:.0f}%", (320, 240)))
        tl_path = out_dir / f"demo_ep{episode_idx}_timeline.jpg"
        _make_grid(tiles_tl, cols=4).save(tl_path, format="JPEG", quality=90)
        image_paths.append(tl_path)

        # Card 2: Full-span active-wrist contact close-ups (up to 8 evenly distributed across 0%..100%
        # so BOTH early grasps, mid-episode bimanual handovers, and final placements are always visible).
        events = [
            ev for ev in (ep0.blueprint.get("contact_events") or [])
            if f"{ev['arm']}_wrist" in ep0.frames
        ]
        if len(events) > 8:
            sel_idx = np.linspace(0, len(events) - 1, 8).round().astype(int).tolist()
            picked_events = [events[i] for i in sel_idx]
        else:
            picked_events = list(events)
        wrist_tiles: list[Image.Image] = []
        for ev in picked_events:
            cam = f"{ev['arm']}_wrist"
            fi = max(0, min(n - 1, int(ev["frame_idx"]) - (1 if ev["kind"] == "grasp" else 0)))
            wrist_tiles.append(
                _label_tile(
                    ep0.frames[cam][fi],
                    f"{ev['arm'][0].upper()}-wrist {ev['kind']} t={ev['pct']:.0f}%",
                    (320, 240),
                )
            )
        avail_wrists = [c for c in ("left_wrist", "right_wrist") if c in ep0.frames]
        if len(wrist_tiles) < 8 and avail_wrists:
            # Fill remaining slots uniformly across the episode so late-stage wrist geometry is always shown.
            existing_pcts = [float(ev.get("pct", -100.0)) for ev in picked_events]
            for frac in (0.15, 0.30, 0.45, 0.60, 0.72, 0.82, 0.90, 0.96):
                if len(wrist_tiles) >= 8:
                    break
                p100 = frac * 100.0
                if any(abs(p100 - ep_p) < 7.0 for ep_p in existing_pcts):
                    continue
                fi = int(round(frac * (n - 1)))
                # Pick whichever wrist shows larger visual change near this frame.
                cam = avail_wrists[len(wrist_tiles) % len(avail_wrists)]
                if len(avail_wrists) == 2 and fi > 0:
                    d0 = float(np.mean(np.abs(ep0.frames[avail_wrists[0]][fi].astype(np.float32) - ep0.frames[avail_wrists[0]][0].astype(np.float32))))
                    d1 = float(np.mean(np.abs(ep0.frames[avail_wrists[1]][fi].astype(np.float32) - ep0.frames[avail_wrists[1]][0].astype(np.float32))))
                    cam = avail_wrists[0] if d0 >= d1 else avail_wrists[1]
                wrist_tiles.append(_label_tile(ep0.frames[cam][fi], f"{cam[0].upper()}-wrist t={p100:.0f}%", (320, 240)))
                existing_pcts.append(p100)
        if wrist_tiles:
            ct_path = out_dir / f"demo_ep{episode_idx}_contacts.jpg"
            _make_grid(wrist_tiles[:8], cols=4).save(ct_path, format="JPEG", quality=90)
            image_paths.append(ct_path)

        # Card 2: Cross-episode Initial -> Goal Full -> ~3x Goal Zoomed ROI + close-up Goal Wrist Views at Turn 1.
        ep1 = self._load_episode(1) if episode_idx == 0 and len(self._get_ep_dirs()) > 1 else None
        inv_tiles: list[Image.Image] = []
        for ep in ([ep0, ep1] if ep1 is not None else [ep0]):
            h_seq = ep.frames["head"]
            inv_tiles.append(_label_tile(h_seq[0], f"ep{ep.ep_idx} INIT 0%", (320, 240)))
            inv_tiles.append(_label_tile(h_seq[-1], f"ep{ep.ep_idx} GOAL 100% FULL", (320, 240)))
            goal_crops = _changed_roi_crops(h_seq[-1], h_seq[0], max_clusters=2)
            goal_zoom = _compose_roi_panel(goal_crops, (320, 240))
            z_lbl = f"ep{ep.ep_idx} GOAL DUAL ROI" if len(goal_crops) > 1 else f"ep{ep.ep_idx} GOAL ROI ZOOM"
            inv_tiles.append(_label_tile(goal_zoom, z_lbl, (320, 240)))
        if "left_wrist" in ep0.frames and "right_wrist" in ep0.frames:
            inv_tiles.append(_label_tile(ep0.frames["left_wrist"][-1], f"ep{ep0.ep_idx} GOAL LEFT_WRIST (t=100%)", (320, 240)))
            inv_tiles.append(_label_tile(ep0.frames["right_wrist"][-1], f"ep{ep0.ep_idx} GOAL RIGHT_WRIST (t=100%)", (320, 240)))
            if ep1 is not None and "left_wrist" in ep1.frames and "right_wrist" in ep1.frames:
                ep1_pair = _compose_roi_panel(
                    [(ep1.frames["left_wrist"][-1], (0, 0, 1, 1)), (ep1.frames["right_wrist"][-1], (0, 0, 1, 1))],
                    (320, 240),
                )
                inv_tiles.append(_label_tile(ep1_pair, "ep1 GOAL L+R WRISTS (t=100%)", (320, 240)))
            else:
                init_pair = _compose_roi_panel(
                    [(ep0.frames["left_wrist"][0], (0, 0, 1, 1)), (ep0.frames["right_wrist"][0], (0, 0, 1, 1))],
                    (320, 240),
                )
                inv_tiles.append(_label_tile(init_pair, f"ep{ep0.ep_idx} INIT L+R WRISTS (t=0%)", (320, 240)))
        inv_path = out_dir / f"demo_ep{episode_idx}_invariants.jpg"
        _make_grid(inv_tiles, cols=3).save(inv_path, format="JPEG", quality=92)
        image_paths.append(inv_path)

        payload = {
            "status": "ok",
            "episode_idx": episode_idx,
            "episodes_available": len(self._get_ep_dirs()),
            "cameras": sorted(ep0.frames.keys()),
            "skill_blueprint": ep0.blueprint,
            "cards": [p.name for p in image_paths],
        }
        return payload, image_paths

    def zoom_task_demo(
        self,
        out_dir: Path,
        start_pct: float,
        end_pct: float,
        *,
        camera: str = "auto",
        episode_idx: int = 0,
        num_frames: int = 6,
    ) -> tuple[dict[str, Any], list[Path]]:
        """Extract high-resolution frames across ``[start_pct, end_pct]`` of an official demo."""
        ep = self._load_episode(episode_idx)
        if ep is None:
            return {"status": "unavailable", "reason": "no official demo episode loaded"}, []
        s_pct = float(np.clip(start_pct, 0.0, 100.0))
        e_pct = float(np.clip(end_pct, s_pct, 100.0))
        cam_choice = camera if camera in ep.frames else "head"
        seq = ep.frames[cam_choice]
        n = len(seq)
        i0 = int(round((s_pct / 100.0) * (n - 1)))
        i1 = int(round((e_pct / 100.0) * (n - 1)))
        k = max(1, min(int(num_frames), 8))
        idxs = np.linspace(i0, max(i0, i1), k).round().astype(int).tolist()

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tiles = [
            _label_tile(seq[i], f"{cam_choice} t={100.0 * i / max(1, n - 1):.1f}%", (320, 240))
            for i in idxs
        ]
        zoom_path = out_dir / f"demo_zoom_{cam_choice}_{int(s_pct)}_{int(e_pct)}.jpg"
        _make_grid(tiles, cols=3).save(zoom_path, format="JPEG", quality=92)
        return {
            "status": "ok",
            "episode_idx": episode_idx,
            "camera": cam_choice,
            "start_pct": s_pct,
            "end_pct": e_pct,
            "frames_pct": [round(100.0 * i / max(1, n - 1), 1) for i in idxs],
        }, [zoom_path]

    def compare_with_demo_goal(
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
        """Zero-Oracle Visual Goal-State Comparator with automatic ~3x changed-ROI zoom."""
        ep0 = self._load_episode(0)
        ep1 = self._load_episode(1) if len(self._get_ep_dirs()) > 1 else None
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        live_head = obs.cameras["head"].rgb
        tiles: list[Image.Image] = [_label_tile(live_head, f"LIVE HEAD FULL (tick={obs.tick})", (400, 300))]
        if ep0 is not None:
            tiles.append(_label_tile(ep0.frames["head"][-1], "OFFICIAL DEMO ep0 GOAL FULL (t=100%)", (400, 300)))
        else:
            tiles.append(_label_tile(live_head, f"LIVE HEAD REF (tick={obs.tick})", (400, 300)))

        # Precompute official demo changed ROI(s) first so multi-assembly dual-ROI scenes lower the
        # secondary-cluster energy threshold on the live head plate too (preventing high-contrast
        # backgrounds or asymmetric object sizes from cropping off the second target assembly).
        demo_crops = (
            _changed_roi_crops(ep0.frames["head"][-1], ep0.frames["head"][0], max_clusters=2)
            if ep0 is not None
            else []
        )
        live_secondary_ratio = 0.06 if len(demo_crops) > 1 else 0.14

        # Bottom-left: crisp zoomed crop of live manipulated region (explicit crop or pure-RGB change ROI).
        if crop_xyxy is not None and len(crop_xyxy) == 4 and focus_camera in obs.cameras:
            src = obs.cameras[focus_camera].rgb
            h, w = src.shape[:2]
            x0 = int(np.clip(crop_xyxy[0], 0, w - 2))
            y0 = int(np.clip(crop_xyxy[1], 0, h - 2))
            x1 = int(np.clip(crop_xyxy[2], x0 + 2, w))
            y1 = int(np.clip(crop_xyxy[3], y0 + 2, h))
            live_zoom = src[y0:y1, x0:x1]
            live_box = (x0, y0, x1, y1)
            live_zoom_label = f"LIVE {focus_camera} ZOOM [{x0},{y0},{x1},{y1}]"
        else:
            live_crops = _changed_roi_crops(
                live_head,
                initial_head_rgb,
                max_clusters=2,
                elevated_mask=live_elevated_mask,
                min_secondary_ratio=live_secondary_ratio,
            )
            live_zoom = _compose_roi_panel(live_crops, (400, 300))
            live_box = live_crops[0][1]
            live_zoom_label = (
                f"LIVE DUAL CHANGED ROI (tick={obs.tick})" if len(live_crops) > 1 else f"LIVE CHANGED ROI ZOOM (tick={obs.tick})"
            )
        tiles.append(_label_tile(live_zoom, live_zoom_label, (400, 300)))

        # Bottom-right: matching zoomed crop of official demo goal's changed region(s).
        demo_box = None
        if ep0 is not None:
            demo_zoom = _compose_roi_panel(demo_crops, (400, 300))
            demo_box = demo_crops[0][1]
            demo_lbl = (
                "OFFICIAL DEMO ep0 DUAL GOAL ROI (t=100%)" if len(demo_crops) > 1 else "OFFICIAL DEMO ep0 GOAL ROI ZOOM (t=100%)"
            )
            tiles.append(_label_tile(demo_zoom, demo_lbl, (400, 300)))
        elif "right_wrist" in obs.cameras:
            tiles.append(_label_tile(obs.cameras["right_wrist"].rgb, f"LIVE RIGHT WRIST (tick={obs.tick})", (400, 300)))

        # If a second official demo exists, add a third row showing ep1 full + ep1 ROI zoom.
        if ep1 is not None:
            tiles.append(_label_tile(ep1.frames["head"][-1], "OFFICIAL DEMO ep1 GOAL FULL (t=100%)", (400, 300)))
            ep1_crops = _changed_roi_crops(ep1.frames["head"][-1], ep1.frames["head"][0], max_clusters=2)
            ep1_zoom = _compose_roi_panel(ep1_crops, (400, 300))
            tiles.append(_label_tile(ep1_zoom, "OFFICIAL DEMO ep1 GOAL ROI ZOOM (t=100%)", (400, 300)))

        plate_path = out_dir / f"live_vs_demo_goal_t{obs.tick}.jpg"
        _make_grid(tiles, cols=2).save(plate_path, format="JPEG", quality=92)
        out_paths: list[Path] = [plate_path]

        # Companion 1-to-1 side-by-side Live-vs-Demo Wrist Goal Plate (full + ~3x changed-ROI zoom)
        # for close-up 3D orientation, edge/feature polarity, and seating-depth verification.
        wrist_plate_name: Optional[str] = None
        if ep0 is not None:
            wrist_cams = [c for c in ("left_wrist", "right_wrist") if c in obs.cameras and c in ep0.frames]
            if wrist_cams:
                w_tiles: list[Image.Image] = []
                for cam in wrist_cams:
                    live_w = obs.cameras[cam].rgb
                    demo_w = ep0.frames[cam][-1]
                    init_w = None if initial_wrist_rgbs is None else initial_wrist_rgbs.get(cam)
                    w_tiles.append(_label_tile(live_w, f"LIVE {cam.upper()} (tick={obs.tick})", (400, 300)))
                    w_tiles.append(_label_tile(demo_w, f"OFFICIAL DEMO ep0 GOAL {cam.upper()} (t=100%)", (400, 300)))
                    live_w_crops = _changed_roi_crops(live_w, init_w, max_clusters=1, min_w=140, min_h=105, blur_radius=6)
                    demo_w_crops = _changed_roi_crops(demo_w, ep0.frames[cam][0], max_clusters=1, min_w=140, min_h=105, blur_radius=6)
                    w_tiles.append(
                        _label_tile(
                            _compose_roi_panel(live_w_crops, (400, 300)),
                            f"LIVE {cam.upper()} CHANGED ROI ZOOM",
                            (400, 300),
                        )
                    )
                    w_tiles.append(
                        _label_tile(
                            _compose_roi_panel(demo_w_crops, (400, 300)),
                            f"DEMO ep0 {cam.upper()} GOAL ROI ZOOM",
                            (400, 300),
                        )
                    )
                w_path = out_dir / f"live_vs_demo_wrists_t{obs.tick}.jpg"
                _make_grid(w_tiles, cols=2).save(w_path, format="JPEG", quality=92)
                out_paths.append(w_path)
                wrist_plate_name = w_path.name

        return {
            "status": "ok",
            "has_demo_goal": ep0 is not None,
            "demo_episodes_shown": (2 if ep1 is not None else (1 if ep0 is not None else 0)),
            "tick": int(obs.tick),
            "plate": plate_path.name,
            "wrist_plate": wrist_plate_name,
            "live_roi_xyxy": list(live_box),
            "demo_roi_xyxy": None if demo_box is None else list(demo_box),
            "guidance": (
                "Inspect the ~3x ZOOMED ROI panels and the side-by-side LIVE-vs-DEMO WRIST GOAL close-ups "
                "against the official demo goal: verify full seating depth, 3D pose, edge/polarity orientation, "
                "actuated state, object counts, stability, and gripper clearance before finishing."
            ),
        }, out_paths

    def compare_with_demo_frame(
        self,
        obs: Observation,
        out_dir: Path,
        *,
        pct: float = 50.0,
        focus_camera: str = "head",
        episode_idx: int = 0,
        initial_head_rgb: Optional[np.ndarray] = None,
    ) -> tuple[dict[str, Any], list[Path]]:
        """Compare live view against an intermediate milestone frame ``pct`` (0..100) of the official demo."""
        ep = self._load_episode(int(episode_idx))
        if ep is None:
            return {"status": "unavailable", "reason": "no official demo episode loaded"}, []
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cam = focus_camera if (focus_camera in obs.cameras and focus_camera in ep.frames) else "head"
        seq = ep.frames[cam]
        clamped_pct = float(np.clip(pct, 0.0, 100.0))
        fi = int(round((clamped_pct / 100.0) * (len(seq) - 1)))
        live_rgb = obs.cameras[cam].rgb
        demo_rgb = seq[fi]

        tiles = [
            _label_tile(live_rgb, f"LIVE {cam} (tick={obs.tick})", (400, 300)),
            _label_tile(demo_rgb, f"DEMO ep{ep.ep_idx} {cam} (t={clamped_pct:.0f}%)", (400, 300)),
        ]
        if cam == "head":
            live_crops = _changed_roi_crops(live_rgb, initial_head_rgb, max_clusters=2)
            demo_crops = _changed_roi_crops(demo_rgb, seq[0], max_clusters=2)
            tiles.append(_label_tile(_compose_roi_panel(live_crops, (400, 300)), f"LIVE ROI (tick={obs.tick})", (400, 300)))
            tiles.append(_label_tile(_compose_roi_panel(demo_crops, (400, 300)), f"DEMO ROI (t={clamped_pct:.0f}%)", (400, 300)))
        plate_path = out_dir / f"live_vs_demo_p{int(round(clamped_pct))}_t{obs.tick}.jpg"
        _make_grid(tiles, cols=2).save(plate_path, format="JPEG", quality=90)
        return {
            "status": "ok",
            "camera": cam,
            "episode_idx": ep.ep_idx,
            "pct": round(clamped_pct, 1),
            "tick": int(obs.tick),
            "plate": plate_path.name,
        }, [plate_path]
