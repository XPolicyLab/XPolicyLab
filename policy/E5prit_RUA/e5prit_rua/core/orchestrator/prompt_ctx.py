"""Prompt construction, compact proprioception footer rendering, and JPEG camera encoding."""

from __future__ import annotations

import base64 as _b64
import io as _io
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from PIL import Image as _Image, ImageDraw as _Draw

if TYPE_CHECKING:
    from e5prit_rua.core.engine.controller import ManipulationEngine

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
_CAM_SEQUENCE = ("head", "left_wrist", "right_wrist")


def _fit_rgb_image(source: Path | _Image.Image | Any, side_cap: int) -> _Image.Image:
    if isinstance(source, Path):
        with _Image.open(source) as handle:
            pic = handle.convert("RGB")
            pic.load()
    elif isinstance(source, _Image.Image):
        pic = source.convert("RGB")
    else:
        pic = _Image.fromarray(source).convert("RGB")

    w_px, h_px = pic.size
    peak = max(w_px, h_px)
    if peak > side_cap:
        scale = float(side_cap) / float(peak)
        new_dims = (max(1, round(w_px * scale)), max(1, round(h_px * scale)))
        pic = pic.resize(new_dims, _Image.Resampling.BILINEAR)
    return pic


def encode_jpeg_b64(img_or_path: Path | _Image.Image | Any, *, max_side: int = 640, quality: int = 86) -> str:
    """Serialize a frame array, PIL image, or path as a size-bounded base64 JPEG string."""
    pic = _fit_rgb_image(img_or_path, max_side)
    sink = _io.BytesIO()
    pic.save(sink, format="JPEG", quality=quality)
    return _b64.b64encode(sink.getvalue()).decode("ascii")


def _paint_caption(draw: _Draw.ImageDraw, xy: tuple[int, int], span_w: int, text: str, tone: tuple[int, int, int]) -> None:
    px, py = xy
    draw.rectangle([px, py, px + span_w, py + 18], fill=(14, 16, 20))
    draw.text((px + 6, py + 3), text, fill=tone)


def _stitch_triptych(views: dict[str, Any], tick_idx: int) -> _Image.Image:
    head_pic = _Image.fromarray(views["head"]).convert("RGB")
    hw, hh = head_pic.size
    half_w, half_h = hw // 2, hh // 2
    sheet = _Image.new("RGB", (hw, hh + half_h), (18, 20, 24))
    sheet.paste(head_pic, (0, 0))
    painter = _Draw.ImageDraw(sheet)
    _paint_caption(painter, (0, 0), 120, f"HEAD (t={tick_idx})", (255, 240, 130))
    wrist_specs = (
        ("left_wrist", 0, half_w, 110, "LEFT_WRIST", (120, 235, 255)),
        ("right_wrist", half_w, hw - half_w, 115, "RIGHT_WRIST", (120, 255, 160)),
    )
    for cam_key, x_off, target_w, tag_w, title, color in wrist_specs:
        if cam_key not in views:
            continue
        sub = _Image.fromarray(views[cam_key]).convert("RGB").resize((target_w, half_h), _Image.Resampling.BILINEAR)
        sheet.paste(sub, (x_off, hh))
        _paint_caption(painter, (x_off, hh), tag_w, title, color)
    return sheet


def encode_live_views_b64(
    engine: ManipulationEngine,
    *,
    max_side: int = 640,
    save_prefix: Optional[str] = None,
    stitched: bool = False,
) -> list[str]:
    """Encode active camera feeds individually or packed into one head-over-wrists plate."""
    cams = engine.obs.cameras
    snapshots = {key: cams[key].rgb for key in _CAM_SEQUENCE if key in cams}
    if save_prefix and engine.recorder is not None:
        for key, pixels in snapshots.items():
            engine.recorder.save_image(f"{save_prefix}_{key}.jpg", pixels)
    if not snapshots:
        return []
    can_stitch = stitched and "head" in snapshots and any(w in snapshots for w in ("left_wrist", "right_wrist"))
    if can_stitch:
        plate = _stitch_triptych(snapshots, int(engine.tick))
        return [encode_jpeg_b64(plate, max_side=max(int(max_side), 720), quality=86)]
    return [encode_jpeg_b64(pixels, max_side=max_side) for pixels in snapshots.values()]


def _arm_telemetry_lines(engine: ManipulationEngine, arm_id: str) -> list[str]:
    arm_obs = engine.obs.arms[arm_id]
    grasp_xyz = [round(float(coord), 4) for coord in engine.grasp_point(arm_id)]
    grip_info = engine.motion.holding_state(arm_id)
    lines = [
        f"  {arm_id}: grasp={grasp_xyz} open={arm_obs.gripper_opening:.3f} "
        f"(cmd={arm_obs.gripper_command:.2f}, hold={grip_info['holding']})"
    ]
    detail = grip_info.get("holding_evidence")
    if isinstance(detail, dict):
        lines.append(
            f"    holding_evidence={detail['state']} "
            f"tip_height_above_support_m={detail['tip_height_above_support_m']}: {detail['note']}"
        )
    return lines


def render_telemetry_block(engine: ManipulationEngine) -> str:
    """Emit a terse status summary covering step count, pacing, and arm grip telemetry."""
    snapshot = engine.obs
    pace = engine.governor.panel()
    tags = [f"tick={snapshot.tick}", f"obs_id={snapshot.obs_id}"]
    ref_ticks, target_ticks = pace.get("demo_reference_ticks"), pace.get("pace_target_ticks")
    if ref_ticks is not None and target_ticks is not None:
        tags.extend((
            f"demo_ref={ref_ticks} ({pace['demo_pace_ratio']:.2f}x)",
            f"pace_target={target_ticks} (margin={pace['pace_margin_ticks']})",
        ))
    tags.append(f"at_initial_pose={pace['at_initial_pose']}")

    output = [f"[{' | '.join(tags)}]"]
    for arm_id in sorted(snapshot.arms):
        output.extend(_arm_telemetry_lines(engine, arm_id))
    note = pace.get("pace_note")
    if note:
        output.append(f"  pace_note: {note}")
    return "\n".join(output)


def _read_template(filename: str) -> str:
    return (TEMPLATES_DIR / filename).read_text(encoding="utf-8").strip()


def assemble_system_prompt(engine: ManipulationEngine) -> str:
    """Combine robot embodiment specs, policy markdown templates, and episode task text."""
    task_body = engine.backend.detailed_instruction() or engine.backend.instruction() or "(no description provided)"
    blocks = (
        "# E5prit-RUA Embodied Manipulation Policy",
        f"## Embodiment Specification\n{engine.profile.notes.strip()}",
        _read_template("session_policy.md"),
        _read_template("principles.md"),
        f"## Official Detail Description\n{task_body}",
    )
    return "\n\n".join(blocks) + "\n"
