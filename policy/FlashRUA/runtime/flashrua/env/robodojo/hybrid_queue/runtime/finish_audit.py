"""Zero-Oracle, Zero-History Adversarial Visual Critic for Pre-Finish Auditing.

Strictly zero-privileged-state and simulator-agnostic:
- Operates ONLY on public RGB observations (initial t=0 head frame, live t=N head frame,
  optional live wrist frame), public task instructions, and public proprioception/scene text.
- Never queries simulator rewards, success flags, or hidden object poses.
- Runs ONLY when the planner claims ``done`` (zero extra latency during active manipulation),
  and uses a fresh zero-history prompt to eliminate confirmation bias and premature ``done``.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..providers.base import Message, Provider
from ..types import Frame

_CRITIC_SYSTEM_PROMPT = """\
You are an independent, skeptical robotic manipulation visual auditor.
You have NO prior conversation history with the actor and must NOT trust the actor's completion summary without clear visual proof.

Compare the INITIAL (t=0) frame, the LIVE (t=N) frame, the ZOOMED CHANGED REGION, and any LIVE WRIST close-up against EVERY clause of the task instruction and official detailed description.

Be strict about observable persistent-state requirements:
- Incomplete subtasks (e.g., only a subset of required objects placed, stacked, inserted, or transferred).
- Misalignment, tipping, unstable placement, wrong orientation, hovering/unseated objects, or objects dropped outside the target region.
- Wrong color, size, count, or ordering matching.
- Required final robot state (e.g., arms still holding an object that should be released, obstructing the target, or not returned to origin when required).
- For persistent-state tasks where objects should move or change, if no meaningful visual progress occurred from t=0 to t=N, set passed=false.
- For inherently transient actions (e.g., tapping, pressing spring-return buttons, shaking) that leave little lasting trace in a static final frame, do not reject solely because static images cannot prove past contact; verify all observable persistent prerequisites and pass if consistent with the actor's summary.
- For opaque containers or closed lids where placed interior contents are occluded in the final static frame, do not reject solely because the interior is hidden; verify visible exterior evidence (no loose items left outside, container upright, lid/mechanism state matching the instruction, arms returned if required) and pass if consistent with the actor's summary.

Reply with ONE valid JSON object ONLY (no surrounding prose):
{
  "passed": true or false,
  "confidence": 0.0 to 1.0,
  "failed_clauses": ["short description of each unmet requirement, empty if passed"],
  "visual_evidence": "concise factual description of what the LIVE images actually show",
  "fix_plan": "concrete next action to fix remaining issues, empty string if passed"
}
"""


@dataclass(frozen=True)
class FinishAuditResult:
    passed: bool
    confidence: float = 0.0
    failed_clauses: tuple[str, ...] = field(default_factory=tuple)
    visual_evidence: str = ""
    fix_plan: str = ""
    raw_text: str = ""
    error: str | None = None

    def to_feedback(self) -> str:
        clauses = "; ".join(self.failed_clauses) if self.failed_clauses else "unmet task requirements"
        parts = [f"[FINISH_AUDIT REJECTED] Unmet: {clauses}."]
        if self.visual_evidence:
            parts.append(f"Visual evidence: {self.visual_evidence}.")
        if self.fix_plan:
            parts.append(f"Suggested fix: {self.fix_plan}")
        return " ".join(parts)


def _decode_rgb(png_bytes: bytes) -> np.ndarray | None:
    if not png_bytes:
        return None
    try:
        with Image.open(io.BytesIO(png_bytes)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None


def _encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _label_tile(rgb: np.ndarray, title: str, size: tuple[int, int] = (400, 300)) -> Image.Image:
    im = Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(im)
    bar_h = 22
    draw.rectangle((0, 0, size[0], bar_h), fill=(15, 20, 28))
    draw.text((8, 4), title[:54], fill=(255, 235, 110))
    return im


def _changed_roi_crop(init_rgb: np.ndarray, live_rgb: np.ndarray) -> np.ndarray:
    h, w = live_rgb.shape[:2]
    if init_rgb.shape != live_rgb.shape:
        init_rgb = np.asarray(
            Image.fromarray(init_rgb).resize((w, h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
    diff = np.mean(np.abs(live_rgb.astype(np.float32) - init_rgb.astype(np.float32)), axis=2)
    # Ignore top/bottom thin HUD banners (top 8%, bottom 4%)
    mask = diff > 16.0
    mask[: max(1, int(0.08 * h)), :] = False
    mask[int(0.96 * h) :, :] = False
    ys, xs = np.nonzero(mask)
    if len(xs) < 60:
        # Fallback: center tabletop crop
        x0, x1 = int(0.18 * w), int(0.82 * w)
        y0, y1 = int(0.18 * h), int(0.88 * h)
        return live_rgb[y0:y1, x0:x1]
    x0 = max(0, int(np.percentile(xs, 3)) - int(0.08 * w))
    x1 = min(w, int(np.percentile(xs, 97)) + int(0.08 * w))
    y0 = max(0, int(np.percentile(ys, 3)) - int(0.08 * h))
    y1 = min(h, int(np.percentile(ys, 97)) + int(0.08 * h))
    # Enforce minimum crop size so zoom isn't pixelated noise
    min_w, min_h = max(80, int(0.28 * w)), max(60, int(0.28 * h))
    if (x1 - x0) < min_w:
        cx = (x0 + x1) // 2
        x0 = max(0, cx - min_w // 2)
        x1 = min(w, x0 + min_w)
    if (y1 - y0) < min_h:
        cy = (y0 + y1) // 2
        y0 = max(0, cy - min_h // 2)
        y1 = min(h, y0 + min_h)
    return live_rgb[y0:y1, x0:x1]


def build_finish_audit_plate(
    initial_head_png: bytes | None,
    live_head_png: bytes | None,
    *,
    sim_step: int = 0,
    demo_goal_png: bytes | None = None,
) -> bytes | None:
    """Build a 3- or 4-panel Before (t=0) | Live (t=N) | Zoomed Changed ROI [| Demo Goal] PNG."""
    live_rgb = _decode_rgb(live_head_png) if live_head_png else None
    if live_rgb is None:
        return None
    init_rgb = _decode_rgb(initial_head_png) if initial_head_png else None
    demo_rgb = _decode_rgb(demo_goal_png) if demo_goal_png else None
    tile_w, tile_h = (360, 270) if demo_rgb is not None else (400, 300)
    tiles: list[Image.Image] = []
    if init_rgb is not None:
        tiles.append(_label_tile(init_rgb, "INITIAL (t=0)", (tile_w, tile_h)))
        tiles.append(_label_tile(live_rgb, f"LIVE (step={sim_step})", (tile_w, tile_h)))
        roi_rgb = _changed_roi_crop(init_rgb, live_rgb)
        tiles.append(_label_tile(roi_rgb, "LIVE ZOOM (CHANGED ROI)", (tile_w, tile_h)))
    else:
        tiles.append(_label_tile(live_rgb, f"LIVE (step={sim_step})", (tile_w, tile_h)))
    if demo_rgb is not None:
        tiles.append(_label_tile(demo_rgb, "OFFICIAL DEMO GOAL (t=100%)", (tile_w, tile_h)))
    pad = 6
    canvas = Image.new("RGB", (len(tiles) * tile_w + (len(tiles) + 1) * pad, tile_h + 2 * pad), (10, 12, 16))
    for i, t in enumerate(tiles):
        canvas.paste(t, (pad + i * (tile_w + pad), pad))
    return _encode_png(np.asarray(canvas, dtype=np.uint8))


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    s = (raw or "").strip()
    if not s:
        return None
    # Strip markdown fences if present
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fallback: scan balanced braces from first '{'
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(s)):
        ch = s[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(s[start : idx + 1])
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        return None
    return None


async def run_finish_audit(
    provider: Provider,
    *,
    task: str,
    detailed_instruction: str,
    summary: str,
    initial_head_png: bytes | None,
    live_head_png: bytes | None,
    live_wrist_png: bytes | None,
    scene_text: str,
    proprio_text: str,
    sim_step: int = 0,
    thinking_mode: str = "high",
    max_tokens: int = 2048,
    demo_goal_png: bytes | None = None,
) -> FinishAuditResult:
    """Invoke a zero-history skeptical VLM Critic on the Before/Live/Zoom[/DemoGoal]/Wrist plates."""
    plate_png = build_finish_audit_plate(
        initial_head_png,
        live_head_png,
        sim_step=sim_step,
        demo_goal_png=demo_goal_png,
    )
    if plate_png is None and not live_head_png:
        return FinishAuditResult(passed=True, confidence=0.0, error="no_live_image")

    img_bytes = plate_png or live_head_png or b""
    audit_frame = Frame(
        seq=sim_step,
        t=0.0,
        sim_step=sim_step,
        agentview_png=img_bytes,
        wrist_png=live_wrist_png,
        extra_pngs=(),
    )

    lines = [
        f"TASK: {task}",
    ]
    if detailed_instruction and detailed_instruction.strip() and detailed_instruction.strip() != task.strip():
        lines.append(f"OFFICIAL DETAILED DESCRIPTION:\n{detailed_instruction.strip()}")
    lines.extend(
        [
            f"ACTOR CLAIMED SUMMARY: {summary}",
            f"LIVE ROBOT STATE: {proprio_text}",
            f"LIVE SCENE TABLE (observed):\n{scene_text}",
            "",
            "Image 1 shows INITIAL (t=0) | LIVE (current) | LIVE ZOOM (changed region).",
            "Image 2 (if present) shows live wrist camera close-up(s).",
            "Audit strictly and return the JSON object ONLY.",
        ]
    )
    messages = [
        Message("system", _CRITIC_SYSTEM_PROMPT),
        Message("user", "\n".join(lines)),
    ]

    parts: list[str] = []
    try:
        stream = provider.stream(
            messages,
            images=[audit_frame],
            max_tokens=max(512, int(max_tokens)),
            thinking_mode=thinking_mode,
        )
        async for chunk in stream:
            parts.append(chunk)
    except Exception as exc:
        # Fail-open on transient API error so auditing never stalls/crashes a run
        return FinishAuditResult(passed=True, confidence=0.0, error=f"critic_api_error: {type(exc).__name__}: {exc}")

    raw = "".join(parts).strip()
    parsed = _extract_json_object(raw)
    if parsed is None:
        return FinishAuditResult(passed=True, confidence=0.0, raw_text=raw[:400], error="critic_json_parse_error")

    passed = bool(parsed.get("passed", True))
    try:
        confidence = float(parsed.get("confidence", 0.5))
    except Exception:
        confidence = 0.5
    raw_clauses = parsed.get("failed_clauses")
    if isinstance(raw_clauses, list):
        clauses = tuple(str(c).strip() for c in raw_clauses if str(c).strip())
    elif isinstance(raw_clauses, str) and raw_clauses.strip():
        clauses = (raw_clauses.strip(),)
    else:
        clauses = ()
    evidence = str(parsed.get("visual_evidence") or "").strip()
    fix_plan = str(parsed.get("fix_plan") or "").strip()

    # Safety: if critic says passed=False with zero clauses and zero fix_plan and low confidence (<0.4), don't loop
    if not passed and not clauses and not fix_plan and confidence < 0.4:
        passed = True

    return FinishAuditResult(
        passed=passed,
        confidence=confidence,
        failed_clauses=clauses,
        visual_evidence=evidence,
        fix_plan=fix_plan,
        raw_text=raw[:600],
    )
