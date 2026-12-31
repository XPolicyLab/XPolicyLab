"""Planner image grids derived from immutable native snapshots."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from io import BytesIO
from typing import Literal

import numpy as np
from PIL import Image

from XPolicyLab.policy.HoloAgent_1_preview.agent.artifacts.mirror import RemoteArtifactMirror
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.toolkit import ImageAttachment, ToolOutput


def horizontal_image_output(output: ToolOutput, *,
                            layout: Literal["horizontal", "separate"] = "horizontal") -> ToolOutput:
    """Optionally join planner views without changing their local pixel grids."""
    if layout == "separate":
        return output
    if layout != "horizontal":
        raise ValueError(f"Unsupported planner image layout: {layout}")
    if len(output.images) < 2:
        return output
    with ExitStack() as stack:
        views = [stack.enter_context(Image.open(BytesIO(image.data))) for image in output.images]
        width = sum(view.width for view in views)
        height = max(view.height for view in views)
        panels = []
        with Image.new("RGB", (width, height), color="black") as combined:
            offset = 0
            for attachment, view in zip(output.images, views):
                combined.paste(view, (offset, 0))
                panels.append({"name": attachment.name, "offset_xy": [offset, 0],
                               "image_size": [view.height, view.width]})
                offset += view.width
            stream = BytesIO()
            combined.save(stream, format="PNG")
    name = "horizontal_views"
    return replace(output, images=[ImageAttachment(stream.getvalue(), name=name)], extra={
        **output.extra,
        "image_layout": {
            "layout": "horizontal", "image_name": name, "image_size": [height, width],
            "panels": panels,
            "pixel_coordinates": "Panels are ordered left to right. Localization uses camera-local pixels; "
                                 "subtract the panel offset_xy from composite (x, y), then use [row, col]=[y, x]. "
                                 "Black padding below shorter panels is not camera data.",
        },
    })


def camera_image(item: dict, *, mirror: RemoteArtifactMirror,
                 image_size: tuple[int, int] | None = None) -> dict:
    """Return local RGB and calibration on the same resized pixel-center grid."""
    reference = mirror.mirror_ref(item["rgb"])
    height, width = item["image_size"]
    if image_size is None or tuple(image_size) == (width, height):
        return {**item, "rgb": reference}
    target_width, target_height = image_size
    with Image.open(BytesIO(mirror.store.read_bytes(reference["artifact_id"]))) as image:
        resized = image.resize((target_width, target_height), Image.Resampling.LANCZOS)
        stream = BytesIO()
        resized.save(stream, format="PNG")
    intrinsic = item.get("intrinsic_K")
    if intrinsic is not None:
        scale_x, scale_y = target_width / width, target_height / height
        transform = np.array([[scale_x, 0, (scale_x - 1) / 2],
                              [0, scale_y, (scale_y - 1) / 2], [0, 0, 1]])
        intrinsic = (transform @ np.asarray(intrinsic)).tolist()
    return {**item, "rgb": mirror.store.put_bytes(stream.getvalue(), "image/png"),
            "image_size": [target_height, target_width], "intrinsic_K": intrinsic}
