"""Single-channel Official Detail Description prompt and live proprioception context formatting."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw

from knowin_agent.runtime.engine import RobotRuntime

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def build_system_prompt(rt: RobotRuntime) -> str:
    """Assemble the clean zero-knowledge system prompt from embodiment notes and principles."""
    parts = [
        "# KnowinAgent Embodied Manipulation Policy",
        "",
        "## Embodiment Specification",
        rt.profile.notes.strip(),
        "",
        (PROMPTS_DIR / "test.md").read_text(encoding="utf-8").strip(),
        "",
        (PROMPTS_DIR / "mode_hybrid.md").read_text(encoding="utf-8").strip(),
        "",
        (PROMPTS_DIR / "principles.md").read_text(encoding="utf-8").strip(),
        "",
        "## Official Detail Description",
        rt.backend.detailed_instruction() or rt.backend.instruction() or "(no description provided)",
    ]
    return "\n".join(parts) + "\n"


def format_live_context(rt: RobotRuntime) -> str:
    """Compact live proprioception + demo-grounded pacing summary appended to every tool response."""
    obs = rt.obs
    panel = rt.governor.panel()
    hdr_parts = [f"tick={obs.tick}", f"obs_id={obs.obs_id}"]
    if panel.get("demo_reference_ticks") is not None:
        hdr_parts.append(f"demo_ref={panel['demo_reference_ticks']} ({panel['demo_pace_ratio']:.2f}x)")
    if panel.get("return_required"):
        hdr_parts.append(f"home_est={panel['return_to_origin_estimate']}")
    hdr_parts.append(f"at_initial_pose={panel['at_initial_pose']}")
    lines = ["[" + " | ".join(hdr_parts) + "]"]
    for arm in sorted(obs.arms):
        st = obs.arms[arm]
        gp = rt.grasp_point(arm)
        hold = rt.motion.holding_state(arm)
        tp = rt.tool_point(arm)
        tool_str = f" tool={[round(float(v), 4) for v in tp]}" if tp is not None else ""
        lines.append(
            f"  {arm}: grasp={[round(float(v), 4) for v in gp]}{tool_str} open={st.gripper_opening:.3f} (cmd={st.gripper_command:.2f}, hold={hold['holding']})"
        )
        if "holding_evidence" in hold:
            ev = hold["holding_evidence"]
            lines.append(
                f"    holding_evidence={ev['state']} tip_height_above_support_m={ev['tip_height_above_support_m']}: {ev['note']}"
            )
    if panel.get("pace_note"):
        lines.append(f"  pace_note: {panel['pace_note']}")
    return "\n".join(lines)


def encode_jpeg_b64(img_or_path: Path | Image.Image | Any, *, max_side: int = 640, quality: int = 86) -> str:
    if isinstance(img_or_path, Path):
        with Image.open(img_or_path) as im:
            rgb = im.convert("RGB")
            rgb.load()
    elif isinstance(img_or_path, Image.Image):
        rgb = img_or_path.convert("RGB")
    else:
        rgb = Image.fromarray(img_or_path).convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = float(max_side) / float(max(w, h))
        rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def live_camera_images_b64(
    rt: RobotRuntime,
    *,
    max_side: int = 640,
    save_prefix: Optional[str] = None,
    stitched: bool = False,
) -> list[str]:
    """Encode current camera frames as separate native-coordinate frames (default) or an optional stitched 3-view plate.

    Separate native 640x480 frames guarantee zero pixel-coordinate offset confusion when picking
    wrist-camera pixels for triangulation or single-point 3D queries; 0-tick diagnostic turns
    skip resending unchanged live frames to keep context compact.
    """
    cams = {c: rt.obs.cameras[c].rgb for c in ("head", "left_wrist", "right_wrist") if c in rt.obs.cameras}
    if save_prefix and rt.recorder is not None:
        for cam, rgb in cams.items():
            rt.recorder.save_image(f"{save_prefix}_{cam}.jpg", rgb)
    if not cams:
        return []

    if stitched and "head" in cams and ("left_wrist" in cams or "right_wrist" in cams):
        head_im = Image.fromarray(cams["head"]).convert("RGB")
        hw, hh = head_im.size
        bw, bh = hw // 2, hh // 2
        plate = Image.new("RGB", (hw, hh + bh), (18, 20, 24))
        plate.paste(head_im, (0, 0))
        dr = ImageDraw.Draw(plate)
        dr.rectangle([0, 0, 120, 18], fill=(14, 16, 20))
        dr.text((6, 3), f"HEAD (t={rt.tick})", fill=(255, 240, 130))
        if "left_wrist" in cams:
            lw = Image.fromarray(cams["left_wrist"]).convert("RGB").resize((bw, bh), Image.Resampling.BILINEAR)
            plate.paste(lw, (0, hh))
            dr.rectangle([0, hh, 110, hh + 18], fill=(14, 16, 20))
            dr.text((6, hh + 3), "LEFT_WRIST", fill=(120, 235, 255))
        if "right_wrist" in cams:
            rw = Image.fromarray(cams["right_wrist"]).convert("RGB").resize((hw - bw, bh), Image.Resampling.BILINEAR)
            plate.paste(rw, (bw, hh))
            dr.rectangle([bw, hh, bw + 115, hh + 18], fill=(14, 16, 20))
            dr.text((bw + 6, hh + 3), "RIGHT_WRIST", fill=(120, 255, 160))
        return [encode_jpeg_b64(plate, max_side=max(int(max_side), 720), quality=86)]

    return [encode_jpeg_b64(rgb, max_side=max_side) for rgb in cams.values()]
