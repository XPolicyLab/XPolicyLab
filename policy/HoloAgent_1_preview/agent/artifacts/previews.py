"""Derived multi-camera previews for saved environment snapshots."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import ExitStack
import io
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .annotations import EXECUTION_STEP_END_LABEL, EXECUTION_STEP_START_LABEL, PREDICTION_CHUNK_LABEL, is_chunk_name


def _execution_labels(labels: Mapping[str, str] | None) -> dict[str, str]:
    result = dict(labels or {})
    result.pop(PREDICTION_CHUNK_LABEL, None)
    start = result.pop(EXECUTION_STEP_START_LABEL, None)
    end = result.pop(EXECUTION_STEP_END_LABEL, None)
    if not isinstance(start, str) or not isinstance(end, str):
        return result
    try:
        start_step, end_step = int(start), int(end)
    except ValueError:
        return result
    if 0 <= start_step < end_step:
        result = {"step": f"{start_step}-{end_step}", **result}
    return result


def _label_lines(labels: Mapping[str, str], font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
                 width: int) -> list[str]:
    lines = []
    for name, value in labels.items():
        text = f"{name}: {' '.join(value.split())}"
        while text:
            end = len(text)
            while end > 1 and font.getlength(text[:end]) > width:
                end -= 1
            if end < len(text):
                boundary = text.rfind(" ", 0, end + 1)
                if boundary > 0:
                    end = boundary
            lines.append(text[:end])
            text = text[end:].lstrip()
    return lines


def labeled_preview(image: Image.Image, labels: Mapping[str, str] | None, *, sidebar: bool = False) -> Image.Image:
    labels = _execution_labels(labels)
    if not labels:
        return image
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    width = max(image.width, 320)
    lines = _label_lines(labels, font, width - 24)
    line_height = font.getbbox("Ag")[3] + 8
    text_height = 24 + line_height * len(lines)
    if sidebar:
        size = (image.width + width, max(image.height, text_height))
        left, top = image.width, 0
    else:
        size = (width, image.height + text_height)
        left, top = 0, image.height
    canvas = Image.new("RGB", size)
    canvas.paste(image)
    draw = ImageDraw.Draw(canvas)
    for index, line in enumerate(lines):
        draw.text((left + 12, top + 12 + index * line_height), line, font=font, fill="white")
    return canvas


def render_snapshot_preview(
    snapshot_id: str,
    snapshot: Mapping[str, Any],
    read_image: Callable[[str], bytes],
    *,
    labels: Mapping[str, str] | None = None,
    hwm_mosaic: bool = False,
) -> tuple[str, bytes] | None:
    if snapshot.get("artifact_type") != "environment_snapshot":
        return None
    cameras = snapshot.get("cameras", {})
    names = sorted(cameras)
    if len(names) < 2:
        return None
    with ExitStack() as stack:
        images = [
            stack.enter_context(Image.open(io.BytesIO(read_image(cameras[name]["rgb"]["artifact_id"]))))
            for name in names
        ]
        slots = {"head": ((320, 256), (0, 0)), "left_wrist": ((160, 128), (0, 256)),
                 "right_wrist": ((160, 128), (160, 256))}
        if hwm_mosaic and set(names) <= slots.keys():
            combined = Image.new("RGB", (320, 384))
            for name, image in zip(names, images):
                size, position = slots[name]
                combined.paste(ImageOps.pad(image.convert("RGB"), size, method=Image.Resampling.BILINEAR), position)
        else:
            combined = Image.new("RGB", (sum(image.width for image in images), max(image.height for image in images)))
            offset = 0
            for image in images:
                combined.paste(image, (offset, 0))
                offset += image.width
        stream = io.BytesIO()
        labeled_preview(combined, labels, sidebar=hwm_mosaic).save(stream, format="PNG")
    filename = f"{snapshot['state_version']:08d}_{snapshot['captured_at']:.6f}_{snapshot_id}.png"
    chunk = (labels or {}).get(PREDICTION_CHUNK_LABEL)
    if is_chunk_name(chunk):
        return f"stitched_views/{chunk}/{filename}", stream.getvalue()
    return f"stitched_views/{filename}", stream.getvalue()
