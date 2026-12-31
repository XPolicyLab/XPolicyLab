"""Extract qualitative motion cues and visual keyframes from official demonstrations.

EEF positions and orientations only inform event selection and classification.
Model-facing summaries contain no measured displacements or replayable poses.
"""

from __future__ import annotations

from base64 import b64encode
from dataclasses import dataclass
from io import BytesIO
from typing import Sequence

import numpy as np


@dataclass
class DemoStage:
    stage_id: int
    start_idx: int
    end_idx: int
    anchor_idx: int
    active_arm: str
    gripper_event: str
    motion_phase: str
    speed_tier: str
    coordination: str = "single-arm"
    transition_cue: str = ""
    approach_mode: str = ""
    grip_span: str = ""

    def to_summary_line(self) -> str:
        tags = []
        if self.approach_mode:
            tags.append(f"approach={self.approach_mode}")
        if self.grip_span:
            tags.append(f"grip_span={self.grip_span}")
        if self.coordination and self.coordination != "single-arm":
            tags.append(self.coordination)
        if self.transition_cue:
            tags.append(self.transition_cue)
        extra = f" [{' | '.join(tags)}]" if tags else ""
        return (
            f"S{self.stage_id:02d} [{self.start_idx:04d}->{self.end_idx:04d} @ {self.anchor_idx:04d}] "
            f"arm={self.active_arm:8s} grip={self.gripper_event:16s} "
            f"phase={self.motion_phase:14s} pace={self.speed_tier}{extra}"
        )


def _detect_gripper_closed_mask(g: np.ndarray) -> np.ndarray:
    """Robust hysteresis gripper-closed mask that catches wide-object grasps (e.g. 0.55-0.75 opening)."""
    arr = np.asarray(g, dtype=float)
    n = len(arr)
    if n == 0:
        return np.zeros(0, dtype=bool)
    g_min, g_max = float(np.min(arr)), float(np.max(arr))
    span = g_max - g_min
    if span <= 0.15:
        return np.zeros(n, dtype=bool)
    enter_closed = g_max - 0.18 * span
    exit_open = g_max - 0.10 * span
    closed = np.zeros(n, dtype=bool)
    state = bool(arr[0] < enter_closed)
    closed[0] = state
    for i in range(1, n):
        v = float(arr[i])
        if not state and v < enter_closed:
            state = True
        elif state and v > exit_open:
            state = False
        closed[i] = state
    return closed


def _classify_motion_phase(
    disp: np.ndarray,
    v_peak: float,
    grip_event: str,
    active_arm: str,
    rot_delta_rad: float,
    *,
    v_p85: float | None = None,
) -> tuple[str, str]:
    if active_arm == "idle":
        if "grasp" in grip_event:
            return "grasp-engage", "steady"
        if "release" in grip_event:
            return "release", "steady"
        return "wait", "still"

    dist = float(np.linalg.norm(disp))
    dz = float(disp[2])
    horiz = float(np.hypot(disp[0], disp[1]))
    has_grip_ev = ("grasp" in grip_event) or ("release" in grip_event)

    eff_v = float(v_p85) if v_p85 is not None else float(v_peak)

    if (not has_grip_ev) and eff_v >= 0.38 and v_peak >= 0.55:
        pace = "fast-dynamic"
    else:
        pace = "steady"

    if "grasp" in grip_event:
        phase = "grasp-engage"
    elif "release" in grip_event:
        phase = "lower-place" if dz < -0.02 else "release"
    elif pace == "fast-dynamic" and dist > 0.04:
        phase = "dynamic-stroke"
    elif rot_delta_rad > 0.55 and dist < 0.08:
        phase = "rotate-align"
    elif dz > 0.04 and dz >= horiz:
        phase = "lift"
    elif dz < -0.04 and abs(dz) >= horiz:
        phase = "lower-place"
    elif horiz > 0.05:
        phase = "transport"
    else:
        phase = "approach"
    return phase, pace


def _quat_angular_delta_rad(q0: np.ndarray, q1: np.ndarray) -> float:
    n0 = float(np.linalg.norm(q0))
    n1 = float(np.linalg.norm(q1))
    if n0 < 1e-8 or n1 < 1e-8:
        return 0.0
    dot = abs(float(np.dot(q0 / n0, q1 / n1)))
    dot = max(-1.0, min(1.0, dot))
    return float(2.0 * np.arccos(dot))


def detect_event_anchors_from_eef(
    eef_states: np.ndarray,
    *,
    fps: float = 25.0,
    target_frames: int = 27,
) -> tuple[list[int], list[DemoStage]]:
    """Event-centered anchor detection (pre-contact / contact / post-contact) and pure-semantic stages."""
    arr = np.asarray(eef_states, dtype=float)
    T = len(arr)
    if T == 0:
        return [], []
    if T == 1:
        return [0], [DemoStage(1, 0, 0, 0, "idle", "hold", "wait", "still")]

    l_pos, l_quat, l_g = arr[:, 0:3], arr[:, 3:7], arr[:, 7]
    r_pos, r_quat, r_g = arr[:, 8:11], arr[:, 11:15], arr[:, 15]

    dt = 1.0 / max(1.0, float(fps))
    l_vel = np.linalg.norm(np.diff(l_pos, axis=0), axis=1) / dt
    r_vel = np.linalg.norm(np.diff(r_pos, axis=0), axis=1) / dt
    tot_vel = np.maximum(l_vel, r_vel)

    # Event-centered anchors: pre-contact (idx-4), contact (idx), post-contact (idx+4)
    anchors: set[int] = {0, T - 1}
    contact_events: set[int] = set()
    for g in (l_g, r_g):
        closed = _detect_gripper_closed_mask(g)
        flips = np.where(np.diff(closed.astype(int)) != 0)[0] + 1
        for idx in flips:
            ii = int(idx)
            contact_events.add(ii)
            anchors.add(ii)
            if ii - 4 >= 0:
                anchors.add(ii - 4)
            if ii + 4 < T:
                anchors.add(ii + 4)

    # Keep local speed peaks for dynamic strokes.
    if len(tot_vel) >= 5:
        v_p90 = float(np.percentile(tot_vel, 90))
        for i in range(1, len(tot_vel) - 1):
            if tot_vel[i] >= v_p90 and tot_vel[i] > tot_vel[i - 1] and tot_vel[i] >= tot_vel[i + 1]:
                anchors.add(int(i + 1))

    min_gap = max(2, T // max(1, target_frames * 2))
    merged: list[int] = []
    for idx in sorted(anchors):
        if not merged or idx - merged[-1] >= min_gap or idx == T - 1:
            merged.append(idx)

    if len(merged) > target_frames:
        sel = [int(round(i * (len(merged) - 1) / (target_frames - 1))) for i in range(target_frames)]
        merged = sorted({merged[s] for s in sel})

    while len(merged) < min(target_frames, T):
        gaps = [(merged[i + 1] - merged[i], i) for i in range(len(merged) - 1)]
        if not gaps:
            break
        max_gap, gi = max(gaps)
        if max_gap <= 1:
            break
        merged.insert(gi + 1, (merged[gi] + merged[gi + 1]) // 2)

    n_stages = min(12, max(6, len(merged) // 2))
    bounds = [int(round(i * (T - 1) / n_stages)) for i in range(n_stages + 1)]
    stages: list[DemoStage] = []
    for s_i in range(n_stages):
        a, b = bounds[s_i], bounds[s_i + 1]
        if b <= a:
            continue
        l_disp = l_pos[b] - l_pos[a]
        r_disp = r_pos[b] - r_pos[a]
        l_move = float(np.linalg.norm(l_disp))
        r_move = float(np.linalg.norm(r_disp))
        if l_move > 0.02 and r_move > 0.02:
            active = "bimanual"
            dom_disp = l_disp if l_move >= r_move else r_disp
            rot_d = max(
                _quat_angular_delta_rad(l_quat[a], l_quat[b]), _quat_angular_delta_rad(r_quat[a], r_quat[b])
            )
        elif l_move >= r_move and l_move > 0.01:
            active = "left"
            dom_disp = l_disp
            rot_d = _quat_angular_delta_rad(l_quat[a], l_quat[b])
        elif r_move > 0.01:
            active = "right"
            dom_disp = r_disp
            rot_d = _quat_angular_delta_rad(r_quat[a], r_quat[b])
        else:
            active = "idle"
            dom_disp = np.zeros(3)
            rot_d = 0.0

        dl_g = float(l_g[b] - l_g[a])
        dr_g = float(r_g[b] - r_g[a])
        events = []
        if dl_g < -0.15:
            events.append("L:grasp")
        elif dl_g > 0.15:
            events.append("L:release")
        if dr_g < -0.15:
            events.append("R:grasp")
        elif dr_g > 0.15:
            events.append("R:release")
        grip_ev = "+".join(events) if events else "hold"

        min_inter_arm = float(np.min(np.linalg.norm(l_pos[a : b + 1] - r_pos[a : b + 1], axis=1)))
        if ("L:grasp" in grip_ev and "R:release" in grip_ev) or (
            "R:grasp" in grip_ev and "L:release" in grip_ev
        ):
            coord = "bimanual-handoff" if min_inter_arm < 0.25 else "bimanual-exchange"
        elif active == "bimanual":
            coord = "bimanual-stabilize" if min_inter_arm < 0.28 else "bimanual-parallel"
        else:
            coord = "single-arm"

        # Center anchor on actual contact event inside [a, b] when present
        ev_in_stage = sorted(e for e in contact_events if a <= e <= b)
        anchor = int(ev_in_stage[len(ev_in_stage) // 2]) if ev_in_stage else int((a + b) // 2)
        cue = "key-contact" if ev_in_stage else ("final-state" if s_i == n_stages - 1 else "")

        vel_src = l_vel if active == "left" else (r_vel if active == "right" else tot_vel)
        seg_vel = vel_src[a : max(a + 1, b)] if len(vel_src) > a else np.zeros(1)
        v_peak = float(np.max(seg_vel)) if len(seg_vel) else 0.0
        v_p85 = float(np.percentile(seg_vel, 85)) if len(seg_vel) else 0.0
        phase, pace = _classify_motion_phase(
            dom_disp, v_peak, grip_ev, active, rot_d, v_p85=v_p85
        )

        dz_abs = abs(float(dom_disp[2]))
        horiz_d = float(np.hypot(dom_disp[0], dom_disp[1]))
        if active == "idle" or (dz_abs < 0.008 and horiz_d < 0.008):
            approach_mode = ""
        elif dz_abs >= 1.5 * max(horiz_d, 1e-4):
            approach_mode = "top-down" if float(dom_disp[2]) <= 0 else "vertical-lift"
        elif horiz_d >= 2.0 * max(dz_abs, 1e-4):
            approach_mode = "side-horizontal"
        else:
            approach_mode = "angled"

        # Qualitative pre-grasp/stage gripper opening tier (narrow / medium / wide, zero numeric replay)
        g_series = l_g if active == "left" else r_g
        g_max_all = max(float(np.max(g_series)), 1e-4)
        g_stage_open = float(np.percentile(g_series[a : b + 1], 90)) / g_max_all
        if "grasp" in grip_ev or "release" in grip_ev:
            grip_span = "narrow" if g_stage_open < 0.48 else ("medium" if g_stage_open < 0.78 else "wide")
        else:
            grip_span = ""

        stages.append(
            DemoStage(
                stage_id=s_i + 1,
                start_idx=int(a),
                end_idx=int(b),
                anchor_idx=anchor,
                active_arm=active,
                gripper_event=grip_ev,
                motion_phase=phase,
                speed_tier=pace,
                coordination=coord,
                transition_cue=cue,
                approach_mode=approach_mode,
                grip_span=grip_span,
            )
        )
    return merged, stages


def build_visual_stages_from_frames(frames_rgb: Sequence[np.ndarray], total_frames: int) -> list[DemoStage]:
    """Pure-visual fallback when parquet is absent: infer left/right/bimanual activity & visual pace from frame diffs."""
    n = len(frames_rgb)
    if n < 2:
        return [
            DemoStage(
                1,
                0,
                max(0, total_frames - 1),
                max(0, total_frames // 2),
                "visual",
                "visual-cue",
                "visual-stage",
                "visual",
            )
        ]
    n_stages = min(10, max(6, n // 3))
    bounds = [int(round(i * (n - 1) / n_stages)) for i in range(n_stages + 1)]
    # Compute global motion scale for qualitative pace
    all_diffs = [
        float(np.mean(np.abs(frames_rgb[i].astype(np.float32) - frames_rgb[i - 1].astype(np.float32))))
        for i in range(1, n)
    ]
    med_d = float(np.median(all_diffs)) if all_diffs else 1.0
    stages: list[DemoStage] = []
    scale = (total_frames - 1) / float(max(1, n - 1))
    for s_i in range(n_stages):
        a, b = bounds[s_i], bounds[s_i + 1]
        if b <= a:
            continue
        f_a = frames_rgb[a].astype(np.float32)
        f_b = frames_rgb[b].astype(np.float32)
        diff = np.mean(np.abs(f_b - f_a), axis=2)
        w = diff.shape[1]
        l_act = float(np.mean(diff[:, : w // 2]))
        r_act = float(np.mean(diff[:, w // 2 :]))
        tot_act = float(np.mean(diff))
        if l_act > 1.5 * r_act and l_act > 2.0:
            arm = "left"
        elif r_act > 1.5 * l_act and r_act > 2.0:
            arm = "right"
        elif max(l_act, r_act) > 2.0:
            arm = "bimanual"
        else:
            arm = "idle"
        pace = "fast-dynamic" if tot_act > 2.2 * med_d else "steady"
        sa, sb = int(round(a * scale)), int(round(b * scale))
        stages.append(
            DemoStage(
                stage_id=s_i + 1,
                start_idx=sa,
                end_idx=sb,
                anchor_idx=(sa + sb) // 2,
                active_arm=arm,
                gripper_event="visual-cue",
                motion_phase="visual-stage",
                speed_tier=pace,
                coordination="bimanual-parallel" if arm == "bimanual" else "single-arm",
                transition_cue="final-state" if s_i == n_stages - 1 else "",
            )
        )
    return stages


def build_start_end_diff_b64(
    start_rgb: np.ndarray, end_rgb: np.ndarray, *, tile_edge: int = 480, quality: int = 84
) -> str:
    """Create a side-by-side START vs GOAL END-STATE high-res comparison image for Turn-0 checklist generation."""
    from PIL import Image, ImageDraw

    h0, w0 = start_rgb.shape[:2]
    scale = tile_edge / float(max(w0, h0))
    tw, th = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
    im_s = Image.fromarray(np.asarray(start_rgb, dtype=np.uint8)).convert("RGB").resize((tw, th), Image.LANCZOS)
    im_e = Image.fromarray(np.asarray(end_rgb, dtype=np.uint8)).convert("RGB").resize((tw, th), Image.LANCZOS)
    canvas = Image.new("RGB", (tw * 2 + 6, th), color=(24, 24, 24))
    canvas.paste(im_s, (0, 0))
    canvas.paste(im_e, (tw + 6, 0))
    draw = ImageDraw.Draw(canvas)
    for x0, lbl in ((6, "DEMO START (f0)"), (tw + 12, "DEMO GOAL END-STATE")):
        draw.rectangle([x0 - 2, 4, x0 + 6 * len(lbl) + 10, 22], fill=(0, 0, 0))
        draw.text((x0 + 2, 7), lbl, fill=(255, 240, 120))
    buf = BytesIO()
    canvas.save(buf, format="JPEG", quality=quality, optimize=True)
    return b64encode(buf.getvalue()).decode("ascii")


def build_auto_diff_zoom_b64(
    start_rgb: np.ndarray,
    end_rgb: np.ndarray,
    *,
    pre_final_rgb: np.ndarray | None = None,
    tile_edge: int = 480,
    quality: int = 84,
    label_prefix: str = "DEMO",
    start_label: str = "START ZOOM",
    end_label: str = "END ZOOM",
) -> str | None:
    """Task-agnostic Auto-Diff Zoom Crop around the highest visual-change region between START and END/PRE-FINAL.

    Uses only raw RGB pixel differences (zero task rules or object priors) to provide a magnified
    side-by-side view of the active manipulation area.
    """
    from PIL import Image, ImageDraw

    s_arr = np.asarray(start_rgb, dtype=np.uint8)
    e_arr = np.asarray(end_rgb, dtype=np.uint8)
    if s_arr.ndim != 3 or e_arr.shape[:2] != s_arr.shape[:2]:
        return None
    H, W = s_arr.shape[:2]
    if H < 32 or W < 32:
        return None

    diff = np.mean(np.abs(e_arr.astype(np.float32) - s_arr.astype(np.float32)), axis=2)
    if pre_final_rgb is not None:
        p_arr = np.asarray(pre_final_rgb, dtype=np.uint8)
        if p_arr.shape[:2] != (H, W):
            pre_final_rgb = None
        elif float(np.percentile(diff, 98)) < 16.0:
            # Only mix pre-final diff when END vs START is nearly static (transient interaction);
            # otherwise |END - START| cleanly isolates manipulated objects without mid-motion robot-arm blur.
            diff_pre = np.mean(np.abs(p_arr.astype(np.float32) - s_arr.astype(np.float32)), axis=2)
            diff = np.maximum(diff, diff_pre)

    # Downsample 4x to suppress single-pixel noise and speed up window scoring
    ds = max(1, min(4, min(H, W) // 16))
    dh, dw = H // ds, W // ds
    small = diff[: dh * ds, : dw * ds].reshape(dh, ds, dw, ds).mean(axis=(1, 3))

    # Ignore top/bottom 4% border artifacts when estimating active region if interior has signal
    work_small = small.copy()
    bh = max(1, int(round(0.05 * dh)))
    if dh > 4 * bh and float(np.max(work_small[bh : dh - bh, :])) >= 14.0:
        work_small[:bh, :] = 0.0
        work_small[dh - bh :, :] = 0.0

    p95 = float(np.percentile(work_small, 95))
    thr = max(18.0, p95 * 0.85)
    mask = work_small >= thr
    if int(np.sum(mask)) < max(4, int(0.004 * dh * dw)):
        thr2 = max(10.0, float(np.percentile(work_small, 90)))
        mask = work_small >= thr2

    if int(np.sum(mask)) >= 4:
        ys, xs = np.where(mask)
        # Trim 2% outlier tails so stray arm edges do not blow up the crop
        y0_s = int(np.percentile(ys, 2))
        y1_s = int(np.percentile(ys, 98)) + 1
        x0_s = int(np.percentile(xs, 2))
        x1_s = int(np.percentile(xs, 98)) + 1
        y0, y1 = y0_s * ds, min(H, y1_s * ds)
        x0, x1 = x0_s * ds, min(W, x1_s * ds)
    else:
        # Static/minimal diff fallback: centered workspace crop
        y0, y1 = int(0.18 * H), int(0.84 * H)
        x0, x1 = int(0.18 * W), int(0.82 * W)

    # Pad ROI by 18% on each side
    pad_y = max(16, int(round(0.18 * (y1 - y0))))
    pad_x = max(16, int(round(0.18 * (x1 - x0))))
    y0, y1 = max(0, y0 - pad_y), min(H, y1 + pad_y)
    x0, x1 = max(0, x0 - pad_x), min(W, x1 + pad_x)

    # Enforce minimum crop dimensions (at least 30% of image edge, >= 120px)
    min_h = min(H, max(120, int(round(0.32 * H))))
    min_w = min(W, max(120, int(round(0.32 * W))))
    if (y1 - y0) < min_h:
        cy = (y0 + y1) // 2
        y0 = max(0, min(H - min_h, cy - min_h // 2))
        y1 = y0 + min_h
    if (x1 - x0) < min_w:
        cx = (x0 + x1) // 2
        x0 = max(0, min(W - min_w, cx - min_w // 2))
        x1 = x0 + min_w

    # If the bbox still spans >65% of total frame area, focus on the highest-energy 58%x58% window
    if ((y1 - y0) * (x1 - x0)) > 0.65 * H * W:
        wh = max(4, int(round(0.58 * dh)))
        ww = max(4, int(round(0.58 * dw)))
        integ = np.pad(work_small, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
        win_sums = integ[wh:, ww:] - integ[:-wh, ww:] - integ[wh:, :-ww] + integ[:-wh, :-ww]
        best_flat = int(np.argmax(win_sums))
        by, bx = divmod(best_flat, win_sums.shape[1])
        y0, y1 = by * ds, min(H, (by + wh) * ds)
        x0, x1 = bx * ds, min(W, (bx + ww) * ds)

    panels: list[tuple[np.ndarray, str]] = [(s_arr[y0:y1, x0:x1], f"{label_prefix} {start_label}")]
    if pre_final_rgb is not None:
        panels.append(
            (np.asarray(pre_final_rgb, dtype=np.uint8)[y0:y1, x0:x1], f"{label_prefix} PRE-FINAL ZOOM")
        )
    panels.append((e_arr[y0:y1, x0:x1], f"{label_prefix} {end_label}"))

    ch, cw = max(1, y1 - y0), max(1, x1 - x0)
    scale = tile_edge / float(max(cw, ch))
    tw, th = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    gap = 6
    canvas = Image.new("RGB", (tw * len(panels) + gap * (len(panels) - 1), th), color=(24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for idx_p, (crop_arr, lbl) in enumerate(panels):
        px = idx_p * (tw + gap)
        im_p = Image.fromarray(crop_arr).convert("RGB").resize((tw, th), Image.LANCZOS)
        canvas.paste(im_p, (px, 0))
        draw.rectangle([px + 4, 4, min(px + tw - 4, px + 6 * len(lbl) + 14), 22], fill=(0, 0, 0))
        draw.text((px + 8, 7), lbl, fill=(140, 255, 190))
    buf = BytesIO()
    canvas.save(buf, format="JPEG", quality=quality, optimize=True)
    return b64encode(buf.getvalue()).decode("ascii")


def build_per_object_end_zooms_b64(
    start_rgb: np.ndarray,
    end_rgb: np.ndarray,
    *,
    pre_final_rgb: np.ndarray | None = None,
    max_regions: int = 2,
    tile_edge: int = 512,
    quality: int = 86,
    label_prefix: str = "DEMO",
) -> list[str]:
    """Task-agnostic per-region START vs END high-res zoom plates via connected components on |END - START|.

    Masks out the bottom robot-base region and segments spatially distinct changed regions so
    multi-object episodes yield dedicated high-magnification crops per manipulated region instead
    of one wide low-detail table crop. Uses purely raw RGB differences (zero task priors).
    """
    from collections import deque
    from PIL import Image, ImageDraw

    s_arr = np.asarray(start_rgb, dtype=np.uint8)
    e_arr = np.asarray(end_rgb, dtype=np.uint8)
    if s_arr.ndim != 3 or e_arr.shape[:2] != s_arr.shape[:2]:
        return []
    H, W = s_arr.shape[:2]
    if H < 32 or W < 32:
        return []

    diff = np.mean(np.abs(e_arr.astype(np.float32) - s_arr.astype(np.float32)), axis=2)
    if pre_final_rgb is not None and float(np.percentile(diff, 98)) < 14.0:
        p_arr = np.asarray(pre_final_rgb, dtype=np.uint8)
        if p_arr.shape[:2] == (H, W):
            diff_pre = np.mean(np.abs(p_arr.astype(np.float32) - s_arr.astype(np.float32)), axis=2)
            diff = np.maximum(diff, diff_pre)

    ds = max(1, min(4, min(H, W) // 16))
    dh, dw = H // ds, W // ds
    small = diff[: dh * ds, : dw * ds].reshape(dh, ds, dw, ds).mean(axis=(1, 3))
    work = small.copy()
    bh_top = max(1, int(round(0.05 * dh)))
    bh_bot = max(1, int(round(0.24 * dh)))
    if dh > (bh_top + bh_bot + 4) and float(np.max(work[bh_top : dh - bh_bot, :])) >= 14.0:
        work[:bh_top, :] = 0.0
        work[dh - bh_bot :, :] = 0.0

    p95 = float(np.percentile(work, 95))
    thr = max(18.0, p95 * 0.80)
    mask = work >= thr
    if int(np.sum(mask)) < max(4, int(0.004 * dh * dw)):
        mask = work >= max(10.0, float(np.percentile(work, 90)))

    if int(np.sum(mask)) < 4:
        fallback = build_auto_diff_zoom_b64(
            s_arr,
            e_arr,
            pre_final_rgb=pre_final_rgb,
            tile_edge=tile_edge,
            quality=quality,
            label_prefix=label_prefix,
        )
        return [fallback] if fallback else []

    # Morphological dilation (radius 3 on 4x grid ~= 12px) merges parts of one object while keeping separated objects distinct.
    dil = mask.copy()
    rad = 3
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            if dy == 0 and dx == 0:
                continue
            y_src0, y_src1 = max(0, -dy), min(dh, dh - dy)
            x_src0, x_src1 = max(0, -dx), min(dw, dw - dx)
            y_dst0, y_dst1 = max(0, dy), min(dh, dh + dy)
            x_dst0, x_dst1 = max(0, dx), min(dw, dw + dx)
            dil[y_dst0:y_dst1, x_dst0:x_dst1] |= mask[y_src0:y_src1, x_src0:x_src1]

    visited = np.zeros((dh, dw), dtype=bool)
    comps: list[tuple[float, int, int, int, int, int]] = []  # (energy, area, y0, y1, x0, x1)
    for r in range(dh):
        for c in range(dw):
            if not dil[r, c] or visited[r, c]:
                continue
            q = deque([(r, c)])
            visited[r, c] = True
            y0 = y1 = r
            x0 = x1 = c
            energy = 0.0
            area = 0
            while q:
                cr, cc = q.popleft()
                if mask[cr, cc]:
                    energy += float(work[cr, cc])
                    area += 1
                    if cr < y0:
                        y0 = cr
                    if cr > y1:
                        y1 = cr
                    if cc < x0:
                        x0 = cc
                    if cc > x1:
                        x1 = cc
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < dh and 0 <= nc < dw and dil[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        q.append((nr, nc))
            if area >= max(4, int(0.002 * dh * dw)):
                comps.append((energy, area, y0 * ds, min(H, (y1 + 1) * ds), x0 * ds, min(W, (x1 + 1) * ds)))

    if not comps:
        fallback = build_auto_diff_zoom_b64(
            s_arr,
            e_arr,
            pre_final_rgb=pre_final_rgb,
            tile_edge=tile_edge,
            quality=quality,
            label_prefix=label_prefix,
        )
        return [fallback] if fallback else []

    comps.sort(key=lambda x: x[0], reverse=True)
    top_e = comps[0][0]
    filtered = [c for c in comps if c[0] >= 0.14 * top_e]

    # Build padded pixel boxes and merge overlapping boxes (>20% IoU / intersection over smaller box)
    raw_boxes: list[list[float]] = []
    min_side = min(H, W, max(128, int(round(0.26 * min(H, W)))))
    for eng, _a, y0, y1, x0, x1 in filtered:
        py = max(18, int(round(0.24 * (y1 - y0))))
        px = max(18, int(round(0.24 * (x1 - x0))))
        by0, by1 = max(0, y0 - py), min(H, y1 + py)
        bx0, bx1 = max(0, x0 - px), min(W, x1 + px)
        if (by1 - by0) < min_side:
            cy = (by0 + by1) // 2
            by0 = max(0, min(H - min_side, cy - min_side // 2))
            by1 = by0 + min_side
        if (bx1 - bx0) < min_side:
            cx = (bx0 + bx1) // 2
            bx0 = max(0, min(W - min_side, cx - min_side // 2))
            bx1 = bx0 + min_side
        merged_flag = False
        for mb in raw_boxes:
            iy = max(0, min(by1, int(mb[2])) - max(by0, int(mb[1])))
            ix = max(0, min(bx1, int(mb[4])) - max(bx0, int(mb[3])))
            inter_a = iy * ix
            min_a = max(
                1, min((by1 - by0) * (bx1 - bx0), (int(mb[2]) - int(mb[1])) * (int(mb[4]) - int(mb[3])))
            )
            if inter_a / float(min_a) > 0.22:
                mb[0] += eng
                mb[1] = min(int(mb[1]), by0)
                mb[2] = max(int(mb[2]), by1)
                mb[3] = min(int(mb[3]), bx0)
                mb[4] = max(int(mb[4]), bx1)
                merged_flag = True
                break
        if not merged_flag:
            raw_boxes.append([eng, by0, by1, bx0, bx1])

    # Score each box favoring regions with strong END-state visual structure (destination over vacated start)
    s_gray = np.mean(s_arr.astype(np.float32), axis=2)
    e_gray = np.mean(e_arr.astype(np.float32), axis=2)
    scored_boxes: list[tuple[float, float, int, int, int, int]] = []
    for eng, by0, by1, bx0, bx1 in raw_boxes:
        y0i, y1i, x0i, x1i = int(by0), int(by1), int(bx0), int(bx1)
        sg = s_gray[y0i:y1i, x0i:x1i]
        eg = e_gray[y0i:y1i, x0i:x1i]
        s_edge = (
            float(np.mean(np.abs(np.diff(sg, axis=0))) + np.mean(np.abs(np.diff(sg, axis=1))))
            if sg.shape[0] > 2 and sg.shape[1] > 2
            else 0.0
        )
        e_edge = (
            float(np.mean(np.abs(np.diff(eg, axis=0))) + np.mean(np.abs(np.diff(eg, axis=1))))
            if eg.shape[0] > 2 and eg.shape[1] > 2
            else 0.0
        )
        end_ratio = e_edge / (s_edge + e_edge + 1e-3)
        rank_score = float(eng) * (0.35 + 1.3 * end_ratio)
        scored_boxes.append((rank_score, float(eng), y0i, y1i, x0i, x1i))

    scored_boxes.sort(key=lambda b: b[0], reverse=True)
    chosen = scored_boxes[: max(1, int(max_regions))]

    out_imgs: list[str] = []
    gap = 6
    for idx_r, (_sc, _eng, y0, y1, x0, x1) in enumerate(chosen, start=1):
        ch, cw = max(1, y1 - y0), max(1, x1 - x0)
        scale = tile_edge / float(max(cw, ch))
        tw, th = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
        im_s = Image.fromarray(s_arr[y0:y1, x0:x1]).convert("RGB").resize((tw, th), Image.LANCZOS)
        im_e = Image.fromarray(e_arr[y0:y1, x0:x1]).convert("RGB").resize((tw, th), Image.LANCZOS)
        canvas = Image.new("RGB", (tw * 2 + gap, th), color=(24, 24, 24))
        canvas.paste(im_s, (0, 0))
        canvas.paste(im_e, (tw + gap, 0))
        draw = ImageDraw.Draw(canvas)
        tag = f"OBJ-{idx_r}" if len(chosen) > 1 else "ACTIVE-ROI"
        for px0, lbl in ((4, f"{label_prefix} {tag} START"), (tw + gap + 4, f"{label_prefix} {tag} GOAL END")):
            draw.rectangle([px0, 4, min(px0 + tw - 8, px0 + 6 * len(lbl) + 12), 22], fill=(0, 0, 0))
            draw.text((px0 + 4, 7), lbl, fill=(140, 255, 190))
        buf_r = BytesIO()
        canvas.save(buf_r, format="JPEG", quality=quality, optimize=True)
        out_imgs.append(b64encode(buf_r.getvalue()).decode("ascii"))
    return out_imgs


def build_contact_pair_zoom_b64(
    pre_rgb: np.ndarray,
    peak_rgb: np.ndarray,
    *,
    tile_edge: int = 512,
    quality: int = 86,
    label_pre: str = "PRE-CONTACT HEAD ZOOM",
    label_peak: str = "PEAK-CONTACT HEAD ZOOM",
) -> str | None:
    """Crop a tight high-res head-camera zoom around the active |PEAK - PRE| contact zone."""
    from PIL import Image, ImageDraw

    a_arr = np.asarray(pre_rgb, dtype=np.uint8)
    b_arr = np.asarray(peak_rgb, dtype=np.uint8)
    if a_arr.ndim != 3 or b_arr.shape != a_arr.shape:
        return None
    H, W = a_arr.shape[:2]
    if H < 32 or W < 32:
        return None

    diff = np.mean(np.abs(b_arr.astype(np.float32) - a_arr.astype(np.float32)), axis=2)
    work = diff.copy()
    y_bot = int(round(0.78 * H))
    if y_bot > 16 and float(np.max(work[:y_bot, :])) >= 8.0:
        work[y_bot:, :] = 0.0
    thr = max(10.0, float(np.percentile(work, 97.5)) * 0.75)
    ys, xs = np.where(work >= thr)
    if len(ys) < 12:
        ys, xs = np.where(work >= max(5.0, float(np.percentile(work, 94))))
    if len(ys) < 8:
        return None

    y0, y1 = int(np.percentile(ys, 5)), int(np.percentile(ys, 95))
    x0, x1 = int(np.percentile(xs, 5)), int(np.percentile(xs, 95))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    side = max(int(round(max(y1 - y0, x1 - x0) * 1.45)), int(round(0.24 * min(H, W))), 112)
    side = min(side, min(H, W))
    half = side // 2
    by0 = max(0, min(H - side, cy - half))
    bx0 = max(0, min(W - side, cx - half))
    by1, bx1 = by0 + side, bx0 + side

    im_a = Image.fromarray(a_arr[by0:by1, bx0:bx1]).convert("RGB").resize((tile_edge, tile_edge), Image.LANCZOS)
    im_b = Image.fromarray(b_arr[by0:by1, bx0:bx1]).convert("RGB").resize((tile_edge, tile_edge), Image.LANCZOS)
    gap = 6
    canvas = Image.new("RGB", (tile_edge * 2 + gap, tile_edge), color=(24, 24, 24))
    canvas.paste(im_a, (0, 0))
    canvas.paste(im_b, (tile_edge + gap, 0))
    draw = ImageDraw.Draw(canvas)
    for px0, lbl in ((4, label_pre), (tile_edge + gap + 4, label_peak)):
        draw.rectangle([px0, 4, min(px0 + tile_edge - 8, px0 + 6 * len(lbl) + 12), 22], fill=(0, 0, 0))
        draw.text((px0 + 4, 7), lbl, fill=(140, 255, 190))
    buf = BytesIO()
    canvas.save(buf, format="JPEG", quality=quality, optimize=True)
    return b64encode(buf.getvalue()).decode("ascii")


def detect_final_stage_occlusion(
    start_rgb: np.ndarray,
    pre_final_rgb: np.ndarray,
    end_rgb: np.ndarray,
) -> bool:
    """Pure-RGB check whether final-stage changes spatially overwrite >=30% of earlier manipulated pixels."""
    s_arr = np.asarray(start_rgb, dtype=np.float32)
    p_arr = np.asarray(pre_final_rgb, dtype=np.float32)
    e_arr = np.asarray(end_rgb, dtype=np.float32)
    if s_arr.ndim != 3 or p_arr.shape != s_arr.shape or e_arr.shape != s_arr.shape:
        return False
    H = s_arr.shape[0]
    y_bot = int(round(0.76 * H))
    early = np.mean(np.abs(p_arr[:y_bot] - s_arr[:y_bot]), axis=2) >= 22.0
    late = np.mean(np.abs(e_arr[:y_bot] - p_arr[:y_bot]), axis=2) >= 22.0
    early_cnt = int(np.sum(early))
    if early_cnt < max(120, int(0.003 * y_bot * s_arr.shape[1])):
        return False
    overlap = int(np.sum(early & late))
    return (overlap / float(early_cnt)) >= 0.30


def select_visual_change_indices(
    frames_rgb: Sequence[np.ndarray],
    *,
    target_frames: int = 27,
) -> list[int]:
    T = len(frames_rgb)
    if T == 0:
        return []
    if T <= target_frames:
        return list(range(T))
    diffs = [
        float(np.mean(np.abs(frames_rgb[i].astype(np.float32) - frames_rgb[i - 1].astype(np.float32))))
        for i in range(1, T)
    ]
    anchors: set[int] = {0, T - 1}
    p85 = float(np.percentile(diffs, 85)) if diffs else 0.0
    for i in range(1, len(diffs) - 1):
        if diffs[i] >= p85 and diffs[i] > diffs[i - 1] and diffs[i] >= diffs[i + 1]:
            anchors.add(i + 1)
    merged = sorted(anchors)
    if len(merged) > target_frames:
        sel = [int(round(i * (len(merged) - 1) / (target_frames - 1))) for i in range(target_frames)]
        merged = sorted({merged[s] for s in sel})
    while len(merged) < target_frames:
        gaps = [(merged[i + 1] - merged[i], i) for i in range(len(merged) - 1)]
        max_gap, gi = max(gaps)
        if max_gap <= 1:
            break
        merged.insert(gi + 1, (merged[gi] + merged[gi + 1]) // 2)
    return merged


def encode_rgb_jpeg_b64(rgb: np.ndarray, *, max_edge: int = 640, quality: int = 82) -> str:
    from PIL import Image

    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
    w, h = img.size
    if max_edge > 0 and max(w, h) > max_edge:
        scale = max_edge / float(max(w, h))
        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return b64encode(buf.getvalue()).decode("ascii")


def build_montage_grids_b64(
    frames_rgb: Sequence[np.ndarray],
    labels: Sequence[str],
    *,
    cols: int = 3,
    rows: int = 3,
    tile_edge: int = 320,
    quality: int = 80,
) -> list[str]:
    from PIL import Image, ImageDraw

    if not frames_rgb:
        return []
    per_grid = cols * rows
    grids: list[str] = []
    for start in range(0, len(frames_rgb), per_grid):
        batch_imgs = frames_rgb[start : start + per_grid]
        batch_lbls = labels[start : start + per_grid]
        h0, w0 = batch_imgs[0].shape[:2]
        scale = tile_edge / float(max(w0, h0))
        tw, th = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
        canvas = Image.new("RGB", (tw * cols, th * rows), color=(18, 18, 18))
        draw = ImageDraw.Draw(canvas)
        for idx, (arr, lbl) in enumerate(zip(batch_imgs, batch_lbls)):
            r, c = divmod(idx, cols)
            tile = (
                Image.fromarray(np.asarray(arr, dtype=np.uint8)).convert("RGB").resize((tw, th), Image.LANCZOS)
            )
            canvas.paste(tile, (c * tw, r * th))
            x0, y0 = c * tw + 4, r * th + 4
            draw.rectangle([x0 - 2, y0 - 2, x0 + min(tw - 8, 6 * len(lbl) + 8), y0 + 14], fill=(0, 0, 0))
            draw.text((x0 + 2, y0), lbl, fill=(255, 240, 120))
        buf = BytesIO()
        canvas.save(buf, format="JPEG", quality=quality, optimize=True)
        grids.append(b64encode(buf.getvalue()).decode("ascii"))
    return grids


def build_wrist_strip_b64(
    frames_rgb: Sequence[np.ndarray],
    labels: Sequence[str],
    *,
    tile_edge: int = 360,
    quality: int = 82,
) -> str | None:
    """Pack 1..3 synchronized key-contact wrist frames into a single crisp horizontal strip."""
    from PIL import Image, ImageDraw

    if not frames_rgb:
        return None
    n = len(frames_rgb)
    h0, w0 = frames_rgb[0].shape[:2]
    scale = tile_edge / float(max(w0, h0))
    tw, th = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
    gap = 4
    canvas = Image.new("RGB", (tw * n + gap * (n - 1), th), color=(20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for idx, (arr, lbl) in enumerate(zip(frames_rgb, labels)):
        x0 = idx * (tw + gap)
        tile = Image.fromarray(np.asarray(arr, dtype=np.uint8)).convert("RGB").resize((tw, th), Image.LANCZOS)
        canvas.paste(tile, (x0, 0))
        draw.rectangle([x0 + 2, 2, x0 + min(tw - 4, 6 * len(lbl) + 12), 18], fill=(0, 0, 0))
        draw.text((x0 + 6, 4), lbl, fill=(140, 255, 180))
    buf = BytesIO()
    canvas.save(buf, format="JPEG", quality=quality, optimize=True)
    return b64encode(buf.getvalue()).decode("ascii")


def build_demo_triplet_strip_b64(
    start_rgb: np.ndarray,
    mid_rgb: np.ndarray,
    end_rgb: np.ndarray,
    *,
    demo_label: str = "DEMO ep1",
    tile_edge: int = 340,
    quality: int = 80,
) -> str | None:
    """Pack START -> MID -> GOAL END frames of an auxiliary demo into a crisp 3-tile horizontal strip."""
    return build_wrist_strip_b64(
        [start_rgb, mid_rgb, end_rgb],
        [f"{demo_label} START", f"{demo_label} MID", f"{demo_label} GOAL END"],
        tile_edge=tile_edge,
        quality=quality,
    )


def extract_macro_cycles_from_eef(
    eef_states: np.ndarray,
    *,
    fps: float = 25.0,
) -> dict[str, object]:
    """Compress raw 16-D EEF trajectory into qualitative Macro-Cycles (zero coordinates/replay)."""
    arr = np.asarray(eef_states, dtype=float)
    T = len(arr)
    if T < 4:
        return {
            "cycle_count": 0,
            "cycles": [],
            "dominant_arms": "unknown",
            "has_handoff": False,
            "has_stabilize": False,
            "has_parallel": False,
            "has_rotate_tilt": False,
            "has_vertical_retract": False,
            "ends_open": True,
        }

    l_pos, l_quat, l_g = arr[:, 0:3], arr[:, 3:7], arr[:, 7]
    r_pos, r_quat, r_g = arr[:, 8:11], arr[:, 11:15], arr[:, 15]

    l_closed = _detect_gripper_closed_mask(l_g)
    r_closed = _detect_gripper_closed_mask(r_g)

    l_flips = [int(i) + 1 for i in np.where(np.diff(l_closed.astype(int)) != 0)[0]]
    r_flips = [int(i) + 1 for i in np.where(np.diff(r_closed.astype(int)) != 0)[0]]

    # Full-timeline bimanual handoff detector (works even across cycle boundaries and wide objects up to 0.48 m):
    # Sender is holding before receiver closes; sender releases within [-6, +28] frames of receiver grasp;
    # receiver STAYS closed after sender releases (ruling out simultaneous bimanual-parallel release).
    dist_all = np.linalg.norm(l_pos - r_pos, axis=1)
    handoff_anchors: list[dict[str, object]] = []
    for sender_name, recv_name, s_flips, r_flips_x, s_cl, r_cl in (
        ("left", "right", l_flips, r_flips, l_closed, r_closed),
        ("right", "left", r_flips, l_flips, r_closed, l_closed),
    ):
        r_grasps_all = [f for f in r_flips_x if r_cl[f]]
        s_rels_all = [f for f in s_flips if not s_cl[f]]
        for gf in r_grasps_all:
            for rf in s_rels_all:
                if -6 <= (rf - gf) <= 28:
                    # Sender must have been holding just prior to handoff
                    if not bool(s_cl[max(0, min(gf, rf) - 2)]):
                        continue
                    # Receiver must remain closed after sender releases (true transfer, not parallel release)
                    check_after = min(T - 1, rf + 6)
                    if not bool(r_cl[check_after]):
                        continue
                    lo_h, hi_h = max(0, min(gf, rf) - 2), min(T - 1, max(gf, rf) + 2)
                    min_d_h = float(np.min(dist_all[lo_h : hi_h + 1]))
                    if min_d_h < 0.48:
                        f_mid = int(round(0.5 * (gf + rf)))
                        if not handoff_anchors or abs(f_mid - int(handoff_anchors[-1]["frame"])) >= max(
                            10, T // 25
                        ):
                            handoff_anchors.append(
                                {
                                    "sender": sender_name,
                                    "receiver": recv_name,
                                    "label": f"bimanual-handoff({'L->R' if sender_name == 'left' else 'R->L'})",
                                    "frame": f_mid,
                                    "receiver_grasp_frame": int(gf),
                                    "sender_release_frame": int(rf),
                                }
                            )
                        break
    handoff_anchors.sort(key=lambda x: int(x["frame"]))

    release_pts = sorted(
        [idx for idx in l_flips if not l_closed[idx]] + [idx for idx in r_flips if not r_closed[idx]]
    )
    merged_cuts: list[int] = []
    for rp in release_pts:
        if not merged_cuts or rp - merged_cuts[-1] >= max(8, T // 30):
            merged_cuts.append(rp)

    if not merged_cuts:
        n_seg = 4
        bounds = [int(round(i * (T - 1) / n_seg)) for i in range(n_seg + 1)]
    else:
        bounds = [0] + [min(T - 1, c + 4) for c in merged_cuts if c + 4 < T - 4] + [T - 1]
        if len(bounds) - 1 > 8:
            sel = [int(round(i * (len(bounds) - 1) / 8)) for i in range(9)]
            bounds = [bounds[s] for s in sel]

    l_max_g = max(float(np.max(l_g)), 1e-4)
    r_max_g = max(float(np.max(r_g)), 1e-4)

    cycles: list[dict[str, object]] = []
    any_handoff = any_stabilize = any_parallel = any_rotate = any_retract = False
    left_used = right_used = False

    l_closed_arr = l_closed
    r_closed_arr = r_closed
    if handoff_anchors:
        any_handoff = True

    for ci in range(len(bounds) - 1):
        a, b = bounds[ci], bounds[ci + 1]
        if b <= a + 1:
            continue
        l_path = float(np.sum(np.linalg.norm(np.diff(l_pos[a : b + 1], axis=0), axis=1)))
        r_path = float(np.sum(np.linalg.norm(np.diff(r_pos[a : b + 1], axis=0), axis=1)))
        l_act = l_path > 0.04 or any(a <= f <= b for f in l_flips)
        r_act = r_path > 0.04 or any(a <= f <= b for f in r_flips)
        if l_act:
            left_used = True
        if r_act:
            right_used = True

        l_grasp_in = [f for f in l_flips if a <= f <= b and l_closed[f]]
        l_rel_in = [f for f in l_flips if a <= f <= b and not l_closed[f]]
        r_grasp_in = [f for f in r_flips if a <= f <= b and r_closed[f]]
        r_rel_in = [f for f in r_flips if a <= f <= b and not r_closed[f]]
        l_hold_frac = float(np.mean(l_closed[a : b + 1]))
        r_hold_frac = float(np.mean(r_closed[a : b + 1]))

        coord = "single-arm"
        arm_role = (
            "left"
            if (l_act and not r_act)
            else ("right" if (r_act and not l_act) else ("bimanual" if (l_act and r_act) else "idle"))
        )
        ho_in_cycle = [h for h in handoff_anchors if (a - 6) <= int(h["frame"]) <= (b + 6)]
        if ho_in_cycle:
            coord = str(ho_in_cycle[0]["label"])
            arm_role = "bimanual"
            any_handoff = True
        elif l_hold_frac > 0.75 and l_path < 0.12 and r_act and r_path > 0.12:
            coord = "bimanual-stabilize(L-holds,R-acts)"
            arm_role = "bimanual"
            any_stabilize = True
        elif r_hold_frac > 0.75 and r_path < 0.12 and l_act and l_path > 0.12:
            coord = "bimanual-stabilize(R-holds,L-acts)"
            arm_role = "bimanual"
            any_stabilize = True
        elif l_act and r_act and min(l_path, r_path) > 0.08:
            coord = "bimanual-parallel"
            arm_role = "bimanual"
            any_parallel = True

        dom_pos = l_pos if (l_path >= r_path) else r_pos
        dom_quat = l_quat if (l_path >= r_path) else r_quat
        dom_g = l_g if (l_path >= r_path) else r_g
        dom_g_max = l_max_g if (l_path >= r_path) else r_max_g
        grasps = l_grasp_in if (l_path >= r_path) else r_grasp_in
        rels = l_rel_in if (l_path >= r_path) else r_rel_in

        if grasps:
            g0 = grasps[0]
            pre_d = dom_pos[g0] - dom_pos[max(a, g0 - 8)]
        else:
            pre_d = dom_pos[min(b, a + (b - a) // 2)] - dom_pos[a]
        dz_a = abs(float(pre_d[2]))
        hor_a = float(np.hypot(pre_d[0], pre_d[1]))
        if dz_a >= 1.4 * max(hor_a, 1e-4):
            approach = "top-down" if float(pre_d[2]) <= 0 else "vertical-lift"
        elif hor_a >= 1.8 * max(dz_a, 1e-4):
            approach = "side-horizontal"
        else:
            approach = "angled"

        if grasps:
            g_open = float(np.percentile(dom_g[max(a, grasps[0] - 6) : grasps[0] + 1], 85)) / dom_g_max
            g_span = "narrow" if g_open < 0.48 else ("medium" if g_open < 0.78 else "wide")
        else:
            g_span = ""

        patterns: list[str] = []
        max_rot = 0.0
        step_r = max(1, (b - a) // 8)
        for k in range(a, b, step_r):
            k2 = min(b, k + step_r * 2)
            max_rot = max(max_rot, _quat_angular_delta_rad(dom_quat[k], dom_quat[k2]))
        if max_rot > 0.65:
            patterns.append("rotate-or-tilt")
            any_rotate = True

        if rels:
            r0 = rels[-1]
            post_end = min(T - 1, r0 + 10)
            if float(dom_pos[post_end, 2] - dom_pos[r0, 2]) > 0.035:
                patterns.append("vertical-retract")
                any_retract = True

        z_seq = dom_pos[a : b + 1, 2]
        z_span_m = round(float(np.ptp(z_seq)), 4) if len(z_seq) else 0.0

        if not grasps and not rels and max(l_path, r_path) > 0.08:
            patterns.append("press-or-sweep")

        l_direct = bool(l_grasp_in and l_rel_in and len(l_grasp_in) == 1 and len(l_rel_in) == 1)
        r_direct = bool(r_grasp_in and r_rel_in and len(r_grasp_in) == 1 and len(r_rel_in) == 1)
        direct_single_pass_cnt = (int(l_direct) + int(r_direct)) if ("handoff" not in coord) else 0
        direct_single_pass = direct_single_pass_cnt > 0
        if direct_single_pass:
            patterns.append("direct-pick-rotate-place" if max_rot > 0.55 else "direct-pick-place")

        dur_pct = max(1, int(round(100.0 * (b - a) / float(max(1, T - 1)))))
        cycles.append(
            {
                "cycle_id": len(cycles) + 1,
                "arm_role": arm_role,
                "coordination": coord,
                "approach": approach,
                "grip_span": g_span,
                "patterns": patterns,
                "z_span_m": z_span_m,
                "start_frame": int(a),
                "end_frame": int(b),
                "duration_pct": dur_pct,
                "has_grasp_or_release": bool(l_grasp_in or l_rel_in or r_grasp_in or r_rel_in),
                "direct_single_pass": direct_single_pass,
                "direct_single_pass_count": direct_single_pass_cnt,
            }
        )

    # Select a clear wrist view before each grasp.
    grasp_engage_anchors: list[dict[str, object]] = []
    for arm_name, flips, closed_arr, g_arr, g_max_val in (
        ("left", l_flips, l_closed_arr, l_g, l_max_g),
        ("right", r_flips, r_closed_arr, r_g, r_max_g),
    ):
        for gf in flips:
            if not closed_arr[gf]:
                continue
            # Keep all distinct grasp-engage frames (both grasps and closed-tip tool engagements are informative).
            pre_f = max(1, int(gf) - 3)
            g_open = float(np.percentile(g_arr[max(0, gf - 6) : gf + 1], 85)) / max(g_max_val, 1e-4)
            span_lbl = "narrow" if g_open < 0.48 else ("medium" if g_open < 0.78 else "wide")
            if (
                not grasp_engage_anchors
                or grasp_engage_anchors[-1]["arm"] != arm_name
                or abs(int(gf) - int(grasp_engage_anchors[-1]["grasp_frame"])) >= max(8, T // 35)
            ):
                grasp_engage_anchors.append(
                    {
                        "arm": arm_name,
                        "pre_frame": pre_f,
                        "grasp_frame": int(gf),
                        "grip_span": span_lbl,
                    }
                )
    grasp_engage_anchors.sort(key=lambda x: int(x["grasp_frame"]))

    # Select the largest rotation while closed.
    reorient_anchor: dict[str, object] | None = None
    best_reorient_rad = 0.95
    for arm_name, closed_arr, quat_arr in (
        ("left", l_closed_arr, l_quat),
        ("right", r_closed_arr, r_quat),
    ):
        run_start: int | None = None
        for ei in range(T):
            if closed_arr[ei] and run_start is None:
                run_start = ei
            elif (not closed_arr[ei] or ei == T - 1) and run_start is not None:
                run_end = ei
                if run_end - run_start >= 10:
                    f_a = min(run_end, run_start + 3)
                    f_b = max(f_a, run_end - 2)
                    ang = _quat_angular_delta_rad(quat_arr[f_a], quat_arr[f_b])
                    if ang > best_reorient_rad:
                        best_reorient_rad = ang
                        reorient_anchor = {
                            "arm": arm_name,
                            "before_frame": int(f_a),
                            "after_frame": int(f_b),
                        }
                run_start = None

    # Prefer a raised wrist view near each release site before the next descent.
    release_lift_anchors: list[dict[str, object]] = []
    for arm_name, flips, closed_arr, pos_arr in (
        ("left", l_flips, l_closed_arr, l_pos),
        ("right", r_flips, r_closed_arr, r_pos),
    ):
        for rf in flips:
            if closed_arr[rf]:
                continue
            rel_xyz = pos_arr[rf]
            best_f = min(T - 1, rf + 2)
            best_sc = -1e9
            peak_z = float(rel_xyz[2])
            hi_lim = min(T - 1, rf + max(20, T // 10))
            for ei in range(min(T - 1, rf + 2), hi_lim + 1):
                if ei > rf + 3 and closed_arr[ei]:
                    break
                dz_up = float(pos_arr[ei, 2] - rel_xyz[2])
                if float(pos_arr[ei, 2]) > peak_z:
                    peak_z = float(pos_arr[ei, 2])
                elif (peak_z - float(rel_xyz[2])) >= 0.03 and (peak_z - float(pos_arr[ei, 2])) >= 0.02:
                    break
                d_xy = float(np.hypot(pos_arr[ei, 0] - rel_xyz[0], pos_arr[ei, 1] - rel_xyz[1]))
                if d_xy > 0.15:
                    break
                if 0.025 <= dz_up <= 0.125:
                    sc = -abs(dz_up - 0.075) * 4.0 - d_xy * 4.5
                else:
                    sc = -1.0 + dz_up * 2.5 - d_xy * 4.5
                if sc > best_sc:
                    best_sc = sc
                    best_f = ei
            if (
                not release_lift_anchors
                or release_lift_anchors[-1]["arm"] != arm_name
                or abs(best_f - int(release_lift_anchors[-1]["frame"])) >= max(6, T // 40)
            ):
                release_lift_anchors.append(
                    {
                        "arm": arm_name,
                        "release_frame": int(rf),
                        "frame": int(best_f),
                    }
                )
    release_lift_anchors.sort(key=lambda x: int(x["release_frame"]))

    # Pure kinematic contact trough anchor (deepest mid-late z-descent local minimum).
    lo_e = min(T - 2, max(4, round(0.24 * (T - 1))))
    hi_e = max(lo_e, min(T - 2, round(0.90 * (T - 1))))
    l_disp0 = np.linalg.norm(l_pos - l_pos[0], axis=1)
    r_disp0 = np.linalg.norm(r_pos - r_pos[0], axis=1)
    contact_anchor: dict[str, object] | None = None
    best_c_score = -1e9
    for ei in range(lo_e, hi_e + 1):
        for arm_name, pos_arr, disp_arr in (
            ("left", l_pos, l_disp0),
            ("right", r_pos, r_disp0),
        ):
            if disp_arr[ei] <= 0.05:
                continue
            drop = float(pos_arr[0, 2] - pos_arr[ei, 2])
            is_local_min = (float(pos_arr[ei, 2]) <= float(pos_arr[ei - 1, 2]) + 1e-4) and (
                float(pos_arr[ei, 2]) <= float(pos_arr[min(T - 1, ei + 1), 2]) + 1e-4
            )
            sc_c = drop + (0.025 if is_local_min else 0.0)
            if sc_c > best_c_score:
                best_c_score = sc_c
                contact_anchor = {
                    "arm": arm_name,
                    "pre_frame": int(max(1, ei - 4)),
                    "peak_frame": int(ei),
                }

    direct_cnt = sum(
        int(c.get("direct_single_pass_count") or (1 if c.get("direct_single_pass") else 0)) for c in cycles
    )

    if left_used and right_used:
        dom_arms = "both-coordinated" if (any_handoff or any_stabilize or any_parallel) else "both-split-sides"
    elif left_used:
        dom_arms = "left-only"
    elif right_used:
        dom_arms = "right-only"
    else:
        dom_arms = "unknown"

    ends_open = bool((not l_closed[-1]) and (not r_closed[-1]))
    l_at_start = float(np.linalg.norm(l_pos[-1] - l_pos[0])) < 0.06
    r_at_start = float(np.linalg.norm(r_pos[-1] - r_pos[0])) < 0.06
    ends_at_home = bool(l_at_start and r_at_start)
    return {
        "cycle_count": len(cycles),
        "cycles": cycles,
        "direct_transfer_count": int(direct_cnt),
        "release_lift_anchors": release_lift_anchors,
        "grasp_engage_anchors": grasp_engage_anchors,
        "handoff_anchors": handoff_anchors,
        "reorient_anchor": reorient_anchor,
        "contact_anchor": contact_anchor,
        "total_eef_frames": T,
        "dominant_arms": dom_arms,
        "has_handoff": any_handoff,
        "has_stabilize": any_stabilize,
        "has_parallel": any_parallel,
        "has_rotate_tilt": any_rotate,
        "has_vertical_retract": any_retract,
        "ends_open": ends_open,
        "ends_at_home": ends_at_home,
    }


def synthesize_cross_demo_summary(
    demo_analyses: Sequence[dict[str, object]], *, primary_demo_id: int | None = None
) -> list[str]:
    """Summarize aligned states using the actual preview IDs, even when the primary has no state stream."""
    valid = [d for d in demo_analyses if d and int(d.get("cycle_count") or 0) > 0]
    if not valid:
        return []
    n = len(valid)
    ids = [int(item.get("demo_id", i)) for i, item in enumerate(valid)]
    if primary_demo_id is None:
        primary_demo_id = ids[0]
    lines: list[str] = [
        f"- Cross-demo qualitative synthesis ({n} official demonstration(s), zero replayable coordinates):"
    ]

    counts = [int(d["cycle_count"]) for d in valid]
    arm_modes = [str(d["dominant_arms"]) for d in valid]
    handoff_n = sum(1 for d in valid if d.get("has_handoff"))
    stab_n = sum(1 for d in valid if d.get("has_stabilize"))
    par_n = sum(1 for d in valid if d.get("has_parallel"))
    rot_n = sum(1 for d in valid if d.get("has_rotate_tilt"))
    ret_n = sum(1 for d in valid if d.get("has_vertical_retract"))
    open_n = sum(1 for d in valid if d.get("ends_open"))
    home_n = sum(1 for d in valid if d.get("ends_at_home"))

    invariants: list[str] = []
    variations: list[str] = []

    if len(set(arm_modes)) == 1:
        invariants.append(f"arm_usage={arm_modes[0]} ({n}/{n})")
    else:
        variations.append(
            f"arm_usage varies by layout ({', '.join(f'ep{ids[i]}:{m}' for i, m in enumerate(arm_modes))})"
        )

    # Detect whether single-arm tasks always use one side in the demos (still remind live layout may mirror)
    if len(set(arm_modes)) == 1 and arm_modes[0] in ("left-only", "right-only"):
        variations.append("mirror active arm if live object/target positions are mirrored relative to demos")

    for label, cnt in (
        ("bimanual-handoff", handoff_n),
        ("bimanual-stabilize", stab_n),
        ("bimanual-parallel", par_n),
        ("rotate-or-tilt", rot_n),
        ("post-release-vertical-retract", ret_n),
    ):
        if cnt == n:
            invariants.append(f"{label} ({cnt}/{n})")
        elif cnt > 0:
            variations.append(f"{label} conditional ({cnt}/{n})")

    if open_n == n:
        invariants.append(f"ends-with-open-grippers ({n}/{n})")
    elif open_n == 0:
        invariants.append(f"ends-with-a-closed-gripper ({n}/{n})")

    if home_n == n:
        invariants.append(f"arms-end-near-start ({n}/{n})")
    elif home_n == 0:
        invariants.append(f"arm-ends-away-from-start ({n}/{n})")

    c_str = str(counts[0]) if min(counts) == max(counts) else f"{min(counts)}..{max(counts)}"
    lines.append(f"  * Macro-cycles across demos: {c_str}")
    dir_counts = [int(d.get("direct_transfer_count") or 0) for d in valid]
    if min(dir_counts) >= 3:
        lines.append(
            f"  * Transfer structure: direct grasp-release cycles ({min(dir_counts)}..{max(dir_counts)} per demo)"
        )
    if invariants:
        lines.append(f"  * Invariants: {'; '.join(invariants)}")
    if variations:
        lines.append(f"  * Layout-dependent variations: {'; '.join(variations)}")

    primary_cycles = valid[ids.index(primary_demo_id)].get("cycles") if primary_demo_id in ids else []
    if primary_cycles:
        lines.append(
            f"  * Primary demo ep{primary_demo_id} macro-cycle structure (with relative duration share):"
        )
    for cyc in primary_cycles or []:
        tags = [str(cyc["coordination"]), f"approach={cyc['approach']}"]
        if cyc.get("grip_span"):
            tags.append(f"grip_span={cyc['grip_span']}")
        for pat in cyc.get("patterns") or []:
            tags.append(str(pat))
        share = int(cyc.get("duration_pct") or 0)
        share_s = f" (~{share:2d}%)" if share > 0 else ""
        lines.append(f"    C{int(cyc['cycle_id']):02d}{share_s} [{cyc['arm_role']:8s}] {' | '.join(tags)}")
    if len(valid) > 1 or primary_demo_id not in ids:
        lines.append(f"  * Cross-demo qualitative orchestration patterns across all {n} demos:")
        for d_i, d_item in enumerate(valid):
            cycs = d_item.get("cycles") or []
            seq = " -> ".join(f"{c.get('arm_role', '?')}({c.get('coordination', '?')})" for c in cycs[:10])
            if len(cycs) > 10:
                seq += f" -> ... ({len(cycs)} cycles)"
            lines.append(f"    ep{ids[d_i]}: n_cycles={len(cycs)} | {seq}")
    return lines
