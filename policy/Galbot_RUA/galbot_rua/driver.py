"""Direct OpenAI Responses API episode driver for Galbot-RUA."""
from __future__ import annotations

import ast
import json
import re
from base64 import b64decode, b64encode
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Sequence

from .boundary import require_public
from .config import defaults, resource
from .demo.official_reader import (
    OFFICIAL_DATASET_COMMIT,
    OFFICIAL_DATASET_ID,
    OfficialDemoSession,
)
from .model_client import DirectResponsesClient, ModelIdentityError
from .runtime.submission.robot_gateway import _recv, _send

TOOL_HEADER = "PUBLIC ROBOT TOOL REFERENCE:\n"
INSTRUCTION_HEADER = "OFFICIAL DETAILED TASK INSTRUCTION:\n"
BENCHMARK = "RoboDojo"
MODEL = defaults().get("model", "")
EFFORT = defaults().get("reasoning_effort", "max")


DEFAULT_MAX_IMAGE_EDGE = 640
DEFAULT_JPEG_QUALITY = 82
DEFAULT_IMAGE_BLOCK_LIMIT = 36
DEFAULT_IMAGE_EVICT_COUNT = 18


DEFAULT_STAGE_MIN_TURNS_COMPLETED = 26
DEFAULT_STAGE_MIN_IMAGES_COMPLETED = 24
DEFAULT_STAGE_MIN_TURNS_RETRY = 12
DEFAULT_STAGE_SOFT_TURNS = 36
DEFAULT_STAGE_SOFT_IMAGES = 32
DEFAULT_STAGE_HARD_IMAGES = 38
DEFAULT_FAIL_QUARANTINE_STREAK = 3


def _decode_rgb_array(raw_b64: str):
    """Decode base64 image bytes into an RGB uint8 numpy array (returns None on failure)."""
    try:
        import numpy as np
        from PIL import Image

        with Image.open(BytesIO(b64decode(raw_b64))) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None


def _build_live_start_now_diff_urls(init_head_b64: str, cur_head_b64: str, *, tile_edge: int = 480) -> list[str]:
    """Build (1) side-by-side LIVE t=0 vs LIVE NOW full view and (2) pixel-diff zoom crop data URLs."""
    try:
        import numpy as np
        from PIL import Image, ImageDraw
    except Exception:
        return []

    s_arr = _decode_rgb_array(init_head_b64)
    e_arr = _decode_rgb_array(cur_head_b64)
    if s_arr is None or e_arr is None:
        return []
    H, W = s_arr.shape[:2]
    if H < 32 or W < 32:
        return []
    if e_arr.shape[:2] != (H, W):
        e_arr = np.asarray(Image.fromarray(e_arr).resize((W, H), Image.LANCZOS), dtype=np.uint8)

    urls: list[str] = []
    # 1. Full side-by-side LIVE t=0 vs LIVE NOW
    scale = tile_edge / float(max(W, H))
    tw, th = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
    im_s = Image.fromarray(s_arr).resize((tw, th), Image.LANCZOS)
    im_e = Image.fromarray(e_arr).resize((tw, th), Image.LANCZOS)
    canvas = Image.new("RGB", (tw * 2 + 6, th), color=(24, 24, 24))
    canvas.paste(im_s, (0, 0))
    canvas.paste(im_e, (tw + 6, 0))
    draw = ImageDraw.Draw(canvas)
    for x0, lbl in ((6, "LIVE START (t=0)"), (tw + 12, "LIVE NOW (PRE-FINISH)")):
        draw.rectangle([x0 - 2, 4, min(canvas.width - 4, x0 + 6 * len(lbl) + 12), 22], fill=(0, 0, 0))
        draw.text((x0 + 2, 7), lbl, fill=(255, 240, 120))
    buf = BytesIO()
    canvas.save(buf, format="JPEG", quality=86, optimize=True)
    urls.append(f"data:image/jpeg;base64,{b64encode(buf.getvalue()).decode('ascii')}")

    # 2. Pure pixel-difference Auto-Diff Zoom Crop around |LIVE NOW - LIVE START|
    diff = np.mean(np.abs(e_arr.astype(np.float32) - s_arr.astype(np.float32)), axis=2)
    ds = max(1, min(4, min(H, W) // 16))
    dh, dw = H // ds, W // ds
    small = diff[: dh * ds, : dw * ds].reshape(dh, ds, dw, ds).mean(axis=(1, 3))
    work_small = small.copy()
    bh = max(1, int(round(0.05 * dh)))
    if dh > 4 * bh and float(np.max(work_small[bh : dh - bh, :])) >= 14.0:
        work_small[:bh, :] = 0.0
        work_small[dh - bh :, :] = 0.0
    thr = max(18.0, float(np.percentile(work_small, 95)) * 0.85)
    mask = work_small >= thr
    if int(np.sum(mask)) < max(4, int(0.004 * dh * dw)):
        mask = work_small >= max(10.0, float(np.percentile(work_small, 90)))
    if int(np.sum(mask)) >= 4:
        ys, xs = np.where(mask)
        y0, y1 = int(np.percentile(ys, 2)) * ds, min(H, (int(np.percentile(ys, 98)) + 1) * ds)
        x0, x1 = int(np.percentile(xs, 2)) * ds, min(W, (int(np.percentile(xs, 98)) + 1) * ds)
    else:
        y0, y1 = int(0.18 * H), int(0.84 * H)
        x0, x1 = int(0.18 * W), int(0.82 * W)
    pad_y = max(16, int(round(0.18 * (y1 - y0))))
    pad_x = max(16, int(round(0.18 * (x1 - x0))))
    y0, y1 = max(0, y0 - pad_y), min(H, y1 + pad_y)
    x0, x1 = max(0, x0 - pad_x), min(W, x1 + pad_x)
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
    if ((y1 - y0) * (x1 - x0)) > 0.65 * H * W:
        wh = max(4, int(round(0.58 * dh)))
        ww = max(4, int(round(0.58 * dw)))
        integ = np.pad(work_small, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
        win_sums = integ[wh:, ww:] - integ[:-wh, ww:] - integ[wh:, :-ww] + integ[:-wh, :-ww]
        by, bx = divmod(int(np.argmax(win_sums)), win_sums.shape[1])
        y0, y1 = by * ds, min(H, (by + wh) * ds)
        x0, x1 = bx * ds, min(W, (bx + ww) * ds)

    ch, cw = max(1, y1 - y0), max(1, x1 - x0)
    zscale = tile_edge / float(max(cw, ch))
    zw, zh = max(1, int(round(cw * zscale))), max(1, int(round(ch * zscale)))
    zc = Image.new("RGB", (zw * 2 + 6, zh), color=(24, 24, 24))
    zc.paste(Image.fromarray(s_arr[y0:y1, x0:x1]).resize((zw, zh), Image.LANCZOS), (0, 0))
    zc.paste(Image.fromarray(e_arr[y0:y1, x0:x1]).resize((zw, zh), Image.LANCZOS), (zw + 6, 0))
    zd = ImageDraw.Draw(zc)
    for x_p, lbl in ((6, "ZOOM START (t=0)"), (zw + 12, "ZOOM NOW")):
        zd.rectangle([x_p - 2, 4, min(zc.width - 4, x_p + 6 * len(lbl) + 12), 22], fill=(0, 0, 0))
        zd.text((x_p + 2, 7), lbl, fill=(140, 255, 190))
    zbuf = BytesIO()
    zc.save(zbuf, format="JPEG", quality=86, optimize=True)
    urls.append(f"data:image/jpeg;base64,{b64encode(zbuf.getvalue()).decode('ascii')}")
    return urls


COMMIT_STAGE_SPEC: dict[str, Any] = {
    "name": "commit_stage",
    "description": (
        "Compact a long or visually dense active working stage into a concise append-only text milestone while automatically preserving "
        "your Python helper signatures (`def`, `lambda`, aliases), static geometric anchors, and fresh live camera views. "
        "Do not use on short low-image tasks (<30 turns and <28 live images). Call at major milestone boundaries once the active stage "
        "reaches >=30 turns OR >=28 live images (`outcome='completed'`), or when abandoning a failing strategy after >=3 consecutive physical blocks/drops/empty grasps "
        "(`outcome='aborted_retry'`, cooldown >=12 turns). Zero simulation steps and no separate verification model."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "stage_name": {"type": "string", "description": "Short identifier for this physical stage."},
            "outcome": {"type": "string", "enum": ["completed", "aborted_retry"]},
            "completed_milestones": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Irreversibly completed sub-goals so far.",
            },
            "static_anchors": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Unchanged static environment geometry anchors (e.g., table z, fixed fixture reference coordinates & axes) safe to reuse.",
            },
            "physical_state": {
                "type": "string",
                "description": "100-180 word factual summary of current movable object poses/states, gripper state, and active spatial constraints.",
            },
            "failure_lessons": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Concise 1-line negative constraints from any failed attempt (what failed & why).",
            },
            "next_focus": {"type": "string", "description": "Single immediate sub-goal for the next stage."},
        },
        "required": ["stage_name", "outcome", "physical_state", "next_focus"],
        "additionalProperties": False,
    },
}


def wire_schema(schema: dict[str, Any]) -> dict[str, Any]:
    if "oneOf" not in schema:
        return schema
    variants = schema["oneOf"]
    required = set.intersection(*(set(v.get("required", ())) for v in variants))
    properties: dict[str, Any] = {}
    for variant in variants:
        for key, value in variant.get("properties", {}).items():
            if key not in properties:
                properties[key] = value
            elif properties[key] != value:
                properties[key] = {}
    return {
        "type": "object",
        "properties": properties,
        "required": sorted(required),
        "additionalProperties": False,
    }


def build_responses_tools(
    arm_tool_specs: Sequence[dict[str, Any]] | None = None,
    *,
    tool_mode: str = "lean",
) -> list[dict[str, Any]]:
    if tool_mode not in ("lean", "full"):
        raise ValueError(f"Unsupported tool_mode: {tool_mode!r}")

    raw_specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    if arm_tool_specs is not None:
        for spec in arm_tool_specs:
            name = spec["name"]
            if name in ("inspect_demo_stage", "commit_stage"):
                continue
            if tool_mode == "lean" and name not in ("python", "finish"):
                continue
            if name not in seen:
                seen.add(name)
                raw_specs.append(spec)
    else:
        raw_specs.append({
            "name": "python",
            "description": "Execute persistent Python code with `np` and `robo` in the isolated episode workspace.",
            "input_schema": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        })
        seen.add("python")
        raw_specs.append({
            "name": "finish",
            "description": "Signal episode completion when all task requirements are satisfied.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["success", "failure", "stuck"]},
                    "summary": {"type": "string"},
                },
                "required": ["status", "summary"],
                "additionalProperties": False,
            },
        })

    raw_specs.append(COMMIT_STAGE_SPEC)
    tools = [
        {
            "type": "function",
            "name": spec["name"],
            "description": spec.get("description", ""),
            "parameters": wire_schema(spec.get("input_schema", {"type": "object", "properties": {}})),
            "strict": False,
        }
        for spec in raw_specs
    ]
    require_public(tools)
    return tools


_COMPACT_METHOD_ARGS: dict[str, tuple[str, ...]] = {
    "robo.move_to": ("path:", "speed:", "stop_on_contact:"),
    "robo.set_gripper": ("opening:",),
}
_COMPACT_KEEP_BODY_METHODS: frozenset[str] = frozenset({
    "robo.pick_and_lift",
    "robo.place_and_retract",
    "robo.settle_contact",
    "robo.preview_move",
})
_COMPACT_CLASS_FIELDS: dict[str, tuple[str, ...]] = {
    "class Move": ("blocked:", "stopped_early:", "dropped:"),
    "class Gripper": ("holding:",),
    "class ObjectSight": ("grasp_yaw:",),
    "class ObjectPose": ("grasp_yaw:",),
    "class SeenPoint": ("surface:",),
    "class WorldPoint": ("xyz:",),
}


def compact_tool_reference(tool_reference_body: str) -> str:
    """Keep API signatures, coordinate conventions and key parameter and result semantics."""
    text = tool_reference_body.partition("\n## Test-time official demonstration inspection")[0].strip()
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith((
            "PUBLIC ROBOT TOOL REFERENCE:",
            "# API reference",
            "Methods and attributes",
            "Result types",
            "Return types",
            "Constants:",
            "Exceptions:",
        )):
            out.append(ln)
            i += 1
            if ln.startswith(("Constants:", "Exceptions:")):
                while i < len(lines) and (lines[i].startswith(" ") or not lines[i].strip()):
                    if lines[i].strip():
                        out.append(lines[i])
                    i += 1
            continue
        if ln.startswith("class Robodojo"):
            out.append(ln)
            i += 1
            buf: list[str] = []
            while i < len(lines) and (lines[i].startswith(" ") or not lines[i].strip()):
                if lines[i].strip():
                    buf.append(lines[i].strip())
                else:
                    if buf:
                        out.append("  " + " ".join(buf))
                        buf = []
                i += 1
            if buf:
                out.append("  " + " ".join(buf))
            continue
        if ln.startswith(("robo.", "class ")):
            sig_lines = [ln.strip()]
            depth = ln.count("(") - ln.count(")")
            i += 1
            while depth > 0 and i < len(lines):
                s = lines[i].strip()
                sig_lines.append(s)
                depth += s.count("(") - s.count(")")
                i += 1
            sig = " ".join(sig_lines)
            sig = re.sub(r"\(\s+", "(", sig)
            sig = re.sub(r"\s+\)", ")", sig)
            sig = re.sub(r",\s+", ", ", sig)
            out.append(sig)
            sym = sig.split("(")[0].split("->")[0].strip()

            body_lines: list[str] = []
            while i < len(lines) and (lines[i].startswith(" ") or not lines[i].strip()):
                body_lines.append(lines[i])
                i += 1

            paras: list[list[str]] = []
            cur_p: list[str] = []
            for bl in body_lines:
                if bl.strip():
                    cur_p.append(bl)
                else:
                    if cur_p:
                        paras.append(cur_p)
                        cur_p = []
            if cur_p:
                paras.append(cur_p)

            if paras:
                summary = " ".join(x.strip() for x in paras[0])
                out.append("  " + summary)

            if sym in _COMPACT_METHOD_ARGS or sym in _COMPACT_CLASS_FIELDS:
                wanted = _COMPACT_METHOD_ARGS.get(sym) or _COMPACT_CLASS_FIELDS.get(sym, ())
                entries: list[str] = []
                cur_ent = ""
                cur_ind: int | None = None
                for p in paras[1:]:
                    for raw_l in p:
                        s = raw_l.strip()
                        ind = len(raw_l) - len(raw_l.lstrip(" "))
                        if s in ("Args:", "Returns:", "Raises:"):
                            if cur_ent:
                                entries.append(cur_ent)
                                cur_ent = ""
                            cur_ind = None
                            continue
                        if re.match(r"^[a-zA-Z0-9_ /]+:", s) and (cur_ind is None or ind <= cur_ind):
                            if cur_ent:
                                entries.append(cur_ent)
                            cur_ent = s
                            cur_ind = ind
                        else:
                            cur_ent = (cur_ent + " " + s).strip() if cur_ent else s
                    if cur_ent:
                        entries.append(cur_ent)
                        cur_ent = ""
                    cur_ind = None
                for ent in entries:
                    if any(ent.startswith(k) for k in wanted):
                        if sym.startswith("class ") and len(ent) > 175:
                            cut = ent.find(". ", 70)
                            if cut != -1 and cut < 185:
                                ent = ent[: cut + 1]
                        out.append("  - " + ent)
            elif sym in _COMPACT_KEEP_BODY_METHODS:
                for p in paras[1:]:
                    txt = " ".join(x.strip() for x in p)
                    if not txt.startswith("Raises:"):
                        out.append("  " + txt)
            continue
        if ln.strip():
            out.append(ln)
        i += 1
    return "\n".join(out)


def build_static_instructions(tool_reference_body: str) -> str:
    if not isinstance(tool_reference_body, str) or not tool_reference_body.strip():
        raise ValueError("empty public tool reference")
    text = "\n\n".join([
        TOOL_HEADER + compact_tool_reference(tool_reference_body),
        resource("prompts/guidance.md").strip(),
    ])
    require_public(text)
    return text


def build_initial_user_message(
    official_instruction: str,
    *,
    demo_summary_text: str = "",
    demo_images_b64: Sequence[str] = (),
) -> dict[str, Any]:
    if not isinstance(official_instruction, str) or not official_instruction.strip():
        raise ValueError("official detailed task instruction required")
    content: list[dict[str, Any]] = [
        {"type": "input_text", "text": INSTRUCTION_HEADER + official_instruction.strip()}
    ]
    if demo_summary_text or demo_images_b64:
        header = demo_summary_text.strip() or (
            f"Official demonstration keyframes ({OFFICIAL_DATASET_ID}@{OFFICIAL_DATASET_COMMIT}, episode-local test-time only)."
        )
        content.append({"type": "input_text", "text": header})
        for b64 in demo_images_b64:
            content.append({
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{b64}",
                "detail": "auto",
            })
    msg = {"role": "user", "content": content}
    require_public(msg)
    return msg


def compress_image_bytes(
    raw: bytes,
    *,
    max_edge: int = DEFAULT_MAX_IMAGE_EDGE,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
) -> tuple[bytes, str]:
    try:
        from PIL import Image

        with Image.open(BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if max_edge > 0 and max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)
            buf = BytesIO()
            rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            return buf.getvalue(), "image/jpeg"
    except Exception:
        return raw, "image/png"


def _sanitize_public_value(value: Any) -> Any:
    from .boundary import PRIVATE_KEY
    if isinstance(value, dict):
        return {
            k: _sanitize_public_value(v)
            for k, v in value.items()
            if not (isinstance(k, str) and PRIVATE_KEY.search(k))
        }
    if isinstance(value, list):
        return [_sanitize_public_value(v) for v in value]
    if isinstance(value, str) and not value.startswith("data:image/"):
        return PRIVATE_KEY.sub("[redacted]", value)
    return value


def format_tool_output(
    call_id: str,
    result_payload: dict[str, Any],
    images_b64: Sequence[str] = (),
    *,
    compress_images: bool = True,
    max_edge: int = DEFAULT_MAX_IMAGE_EDGE,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
) -> dict[str, Any]:
    try:
        require_public(result_payload)
    except ValueError:
        result_payload = _sanitize_public_value(result_payload)
        require_public(result_payload)
    serialized = json.dumps(result_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    if not images_b64:
        return {"type": "function_call_output", "call_id": call_id, "output": serialized}

    content: list[dict[str, Any]] = [{"type": "input_text", "text": serialized}]
    img_names = result_payload.get("images") if isinstance(result_payload.get("images"), list) else []
    for idx, item in enumerate(images_b64):
        raw = b64decode(item) if isinstance(item, str) else bytes(item)
        name = str(img_names[idx]) if idx < len(img_names) else ""
        is_display = name.startswith(("display_", "start_vs_now", "zoom_start_vs_now"))
        if compress_images:
            edge = max(max_edge, 1024) if is_display else max_edge
            qual = max(jpeg_quality, 92) if is_display else jpeg_quality
            encoded, mime = compress_image_bytes(raw, max_edge=edge, jpeg_quality=qual)
        else:
            encoded, mime = raw, "image/jpeg" if raw.startswith(b"\xff\xd8") else "image/png"
        b64 = b64encode(encoded).decode("ascii")
        content.append({
            "type": "input_image",
            "image_url": f"data:{mime};base64,{b64}",
            "detail": "auto",
        })
    return {"type": "function_call_output", "call_id": call_id, "output": content}


def evict_oldest_image_block(
    history: list[dict[str, Any]],
    *,
    max_images: int = DEFAULT_IMAGE_BLOCK_LIMIT,
    evict_count: int = DEFAULT_IMAGE_EVICT_COUNT,
) -> int:
    """Tiered sliding-window eviction for live tool-output images.

    The initial scene and committed summaries are stored separately.
    Among live tool-output images:
      1. Stale transient display/ROI crop images (`display_*`) are evicted first
         (keeping the 6 most recent display images) so ROI zoom crops
         never crowd out global camera views.
      2. Remaining middle-history global frames are evicted in smaller batches
         while preserving the earliest 2 anchor frames and the recent window.
    """
    locations: list[tuple[list[dict[str, Any]], int, bool]] = []
    for item in history:
        output = item.get("output") if isinstance(item, dict) else None
        if isinstance(output, list):
            img_names: list[str] = []
            if output and isinstance(output[0], dict) and output[0].get("type") == "input_text":
                try:
                    meta = json.loads(output[0].get("text") or "{}")
                    if isinstance(meta, dict) and isinstance(meta.get("images"), list):
                        img_names = [str(n) for n in meta["images"]]
                except Exception:
                    img_names = []
            img_pos = 0
            for idx, part in enumerate(output):
                if isinstance(part, dict) and part.get("type") == "input_image":
                    name = img_names[img_pos] if img_pos < len(img_names) else ""
                    is_display = name.startswith("display_")
                    locations.append((output, idx, is_display))
                    img_pos += 1
    if len(locations) <= max_images:
        return 0
    evicted = 0
    if len(locations) > 20 and max_images >= 20:
        # Phase 1: evict stale transient display/crop images first (keep latest 6)
        display_locs = [(pl, i) for pl, i, is_d in locations if is_d]
        stale_displays = display_locs[:-6] if len(display_locs) > 6 else []
        need_min = max(1, len(locations) - max_images)
        target_budget = max(need_min, min(evict_count, 12))
        for parts_list, idx in stale_displays[:target_budget]:
            parts_list[idx] = {
                "type": "input_text",
                "text": "[earlier transient display/crop image evicted for context budget]",
            }
            evicted += 1
        if len(locations) - evicted <= max_images:
            return evicted
        # Phase 2: evict stale middle-history global frames
        remaining = [(pl, i) for pl, i, is_d in locations if not (is_d and (pl, i) in stale_displays[:evicted])]
        keep_early = 2
        keep_recent = max(12, max_images - 12)
        evictable = remaining[keep_early : max(keep_early, len(remaining) - keep_recent)]
        if not evictable:
            evictable = remaining[: max(1, len(remaining) - max_images)]
        rem_budget = max(1, min(max(6, min(evict_count, 12)), len(evictable)) - evicted)
        for parts_list, idx in evictable[:rem_budget]:
            parts_list[idx] = {
                "type": "input_text",
                "text": "[middle-history live image evicted for context budget; text measurements retained]",
            }
            evicted += 1
        return evicted
    to_evict = min(evict_count, len(locations))
    for parts_list, idx, _ in locations[:to_evict]:
        parts_list[idx] = {
            "type": "input_text",
            "text": "[middle-history live image evicted for context budget; text measurements retained]",
        }
    return to_evict


def _extract_python_defs(code: str, registry: dict[str, str]) -> None:
    """Remember top-level helper signatures from successful cells in this episode."""
    if not isinstance(code, str) or not code.strip():
        return
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_"):
                continue
            try:
                args_str = ast.unparse(node.args)
            except Exception:
                args_str = "..."
            ret_str = ""
            if node.returns is not None:
                try:
                    ret_str = f" -> {ast.unparse(node.returns)}"
                except Exception:
                    ret_str = ""
            doc = ast.get_docstring(node) or ""
            first_doc = doc.strip().splitlines()[0][:80] if doc.strip() else ""
            sig = f"def {node.name}({args_str}){ret_str}"
            if first_doc:
                sig += f"  # {first_doc}"
            registry[node.name] = sig
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            registry[node.name] = f"class {node.name}"
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tname = node.targets[0].id
            if tname.startswith("_"):
                continue
            if isinstance(node.value, ast.Lambda):
                try:
                    args_str = ast.unparse(node.value.args)
                    body_s = ast.unparse(node.value.body)[:60]
                except Exception:
                    args_str, body_s = "...", "..."
                registry[tname] = f"{tname} = lambda {args_str}: {body_s}"
            elif isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name) and node.value.value.id == "robo":
                registry[tname] = f"{tname} = robo.{node.value.attr}"
            elif isinstance(node.value, ast.Name) and node.value.id in registry:
                registry[tname] = f"{tname} = {node.value.id}  # alias"

            else:
                registry.pop(tname, None)
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    registry.pop(target.id, None)


def _is_physical_failure_output(payload: dict[str, Any]) -> bool:
    """Detect deterministic physical motion/grasp failures (never normal gripper open or Python syntax typos)."""
    if not isinstance(payload, dict):
        return False
    if payload.get("exception") or payload.get("error"):
        return False
    stdout = "\n".join(str(payload.get(k) or "") for k in ("stdout", "value"))
    if any(
        tok in stdout
        for tok in (
            "blocked=True",
            "blocked True",
            "'blocked': True",
            "dropped=True",
            "dropped True",
            "'dropped': True",
            "slipped/dropped",
            "reached=False",
            "reached False",
            "'reached': False",
            "'status': 'failed'",
        )
    ):
        return True
    if ("commanded='closed'" in stdout or 'commanded="closed"' in stdout) and "holding=False" in stdout:
        return True
    if ("'holding': False" in stdout or "'holding':False" in stdout) and "'width_m':" in stdout and "'placed':" not in stdout and "'commanded': 'open'" not in stdout:
        return True
    return False


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, (list, tuple)):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    return [s] if s else []


def _count_images_in_items(items: Sequence[dict[str, Any]]) -> int:
    total = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        output = item.get("output")
        if isinstance(output, list):
            for part in output:
                if isinstance(part, dict) and part.get("type") == "input_image":
                    total += 1
        content = item.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "input_image":
                    total += 1
    return total


def _format_stage_commit_text(stage_idx: int, args: dict[str, Any]) -> str:
    stage_name = str(args.get("stage_name") or f"stage_{stage_idx}").strip()
    outcome = str(args.get("outcome") or "completed").strip()
    milestones = _as_str_list(args.get("completed_milestones"))
    anchors = _as_str_list(args.get("static_anchors"))
    phys_state = str(args.get("physical_state") or "").strip()
    lessons = _as_str_list(args.get("failure_lessons"))
    next_focus = str(args.get("next_focus") or "").strip()
    lines = [
        f"[COMMITTED STAGE {stage_idx}: {stage_name} | outcome={outcome}]",
    ]
    if milestones:
        lines.append("Completed milestones: " + "; ".join(milestones))
    if anchors:
        lines.append("Static environment anchors (unchanged): " + "; ".join(anchors))
    if phys_state:
        lines.append("Physical state: " + phys_state)
    if lessons:
        lines.append("Failure lessons (do not repeat): " + "; ".join(lessons))
    if next_focus:
        lines.append("Next focus: " + next_focus)
    return "\n".join(lines)


def _episode_ended(result: dict[str, Any]) -> bool:
    return result.get("terminal") is True or bool(result.get("episode_finished"))


_VIEW_CODE = "robo.show('cam_head'); robo.show('cam_left_wrist'); robo.show('cam_right_wrist')"
_STATE_CODE = """
_rua_snapshot = robo.state()
for _rua_arm in (_rua_snapshot.left, _rua_snapshot.right):
    print('tcp', _rua_arm.tcp_pos, 'pitch/yaw/roll', _rua_arm.pitch, _rua_arm.yaw, _rua_arm.roll,
          'gripper', _rua_arm.gripper)
"""


def _capture_views(execute_tool, *, with_state: bool = False):
    """A read-only cell. The worker can omit an unavailable camera."""
    code = _VIEW_CODE + (_STATE_CODE if with_state else "")
    result, images = execute_tool("python", {"code": code})
    names = result.get("images") or []
    views = {
        name: image for name, image in zip(names, images or ())
        if name in ("cam_head.png", "cam_left_wrist.png", "cam_right_wrist.png")
    }
    return result, views


def _view_parts(views: dict[str, str], compress_images: bool) -> list[dict[str, Any]]:
    parts = []
    for name, image in views.items():
        raw = b64decode(image)
        mime = "image/png"
        if compress_images:
            raw, mime = compress_image_bytes(raw, max_edge=DEFAULT_MAX_IMAGE_EDGE, jpeg_quality=92)
        parts.extend([
            {"type": "input_text", "text": name},
            {"type": "input_image", "image_url": f"data:{mime};base64,{b64encode(raw).decode('ascii')}"},
        ])
    return parts


def _verify_finish(execute_tool, initial_head: str | None):
    result, views = _capture_views(execute_tool)
    if _episode_ended(result):
        return result, list(views.values())
    current_head = views.get("cam_head.png")
    if initial_head and current_head:
        urls = _build_live_start_now_diff_urls(initial_head, current_head, tile_edge=640)
        for name, url in zip(("start_vs_now.jpg", "zoom_start_vs_now.jpg"), urls):
            views[name] = url.split(",", 1)[1]
    return {
        "status": "finish_verification_required",
        "images": list(views),
        "message": (
            "Do not assume the task is complete. Audit every requirement critically against the "
            "attached live views and start-vs-now diffs:\n"
            "1. Goal state & 3D orientation: confirm every manipulated object's position, "
            "uprightness, full 3D orientation, containment, and post-release stability.\n"
            "2. Visual blind spots: a single still frame can hide small seating, alignment, "
            "contact, or actuation gaps—verify borderline states from another viewpoint or adjust "
            "firmly before finishing.\n"
            "3. Ordered / occluded steps & robot posture: confirm earlier states verified before "
            "occlusion and confirm required arm and gripper posture. Correct any defect before "
            "calling finish again."
        ),
    }, list(views.values())


def _stage_snapshot(execute_tool, helpers: dict[str, str], compress_images: bool):
    result, views = _capture_views(execute_tool, with_state=True)
    if _episode_ended(result):
        return result, None
    if result.get("exception") or result.get("error") or not views:
        return {"status": "commit_stage_deferred", "message": "Live snapshot unavailable. Continue directly."}, None
    context = [
        "New stage. Re-measure movable objects from the current views. Only fixed anchors may be reused.",
        "Live arm state (left, right):",
        str(result.get("stdout") or "").strip(),
    ]
    if helpers:
        context.append("Python helpers defined in this episode:")
        context.extend(list(helpers.values())[-35:])
    content = [{"type": "input_text", "text": "\n".join(context)}, *_view_parts(views, compress_images)]
    require_public(content)
    return {"status": "commit_stage_applied", "images": list(views)}, {"role": "user", "content": content}


def _stage_ready(args: dict[str, Any], turns: int, images: int) -> bool:
    if args.get("outcome") == "aborted_retry":
        return turns >= DEFAULT_STAGE_MIN_TURNS_RETRY
    return turns >= DEFAULT_STAGE_MIN_TURNS_COMPLETED or images >= DEFAULT_STAGE_MIN_IMAGES_COMPLETED


def _stage_notice(result: dict[str, Any], turns: int, images: int, failures: int) -> None:
    if failures >= DEFAULT_FAIL_QUARANTINE_STREAK and turns >= DEFAULT_STAGE_MIN_TURNS_RETRY:
        result["failure_quarantine_notice"] = (
            f"{failures} consecutive physical failures. Change the approach. At a safe boundary "
            "use commit_stage(outcome='aborted_retry', ...) to record the cause and the new plan."
        )
    elif turns >= DEFAULT_STAGE_SOFT_TURNS or images >= DEFAULT_STAGE_SOFT_IMAGES:
        urgency = "At the next safe boundary" if images >= DEFAULT_STAGE_HARD_IMAGES else "At a major milestone"
        result["context_budget_notice"] = (
            f"Active stage has {turns} turns and {images} images. {urgency}, use commit_stage "
            "to retain the milestones and replace stale history with a fresh snapshot."
        )


class SocketArmClient:
    """Direct socket client to `cell_worker.py` without MCP/HTTP overhead."""

    def __init__(self, control_socket: Any):
        self._sock = control_socket

    def get_specs(self) -> list[dict[str, Any]]:
        _send(self._sock, {"name": "spec", "arguments": {}})
        reply = _recv(self._sock)
        if isinstance(reply, list):
            return list(reply)
        return list(reply["spec"])

    def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        _send(self._sock, {"name": name, "arguments": arguments})
        reply = _recv(self._sock)
        return dict(reply.get("result") or {}), list(reply.get("images") or [])


@dataclass
class EpisodeRunSummary:
    turns: int = 0
    tool_calls: int = 0
    finished: bool = False
    evicted_images: int = 0
    requests_audited: int = 0
    public_boundary_pass: bool = True
    demo_overview_images: int = 0
    demo_stages_count: int = 0
    demos_loaded_count: int = 0
    demos_loaded_ids: list[int] = field(default_factory=list)
    turn0_live_images: int = 0
    demo_frames_dropped_after_synthesis: bool = False
    mid_episode_demo_inspection: bool = False
    stage_commits_total: int = 0
    stage_commits_aborted: int = 0
    stage_commits_rejected: int = 0
    finish_verification_triggered: bool = False
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    usage_per_turn: list[dict[str, Any]] = field(default_factory=list)

    @property
    def kv_cache_hit_rate(self) -> float:
        return (self.cached_tokens / self.input_tokens) if self.input_tokens > 0 else 0.0


class OfficialDemoRequiredError(RuntimeError):
    """Raised when mandatory official demonstrations cannot be loaded before evaluation."""


def _official_overview(root: Path | None, task_name: str | None, instruction: str, head: str | None) -> dict[str, Any]:
    if root is None:
        return {"status": "unavailable", "reason": "no official demo root configured"}
    try:
        cfg = defaults()
        dcfg = cfg.get("official_demo", {})
        demo_session = OfficialDemoSession(
            demo_root=Path(root),
            task_name=task_name,
            official_instruction=instruction,
            episode_started=True,
            storyboard_frames=int(dcfg.get("storyboard_frames", 27)),
            grid_cols=int(dcfg.get("grid_cols", 3)),
            grid_rows=int(dcfg.get("grid_rows", 3)),
            tile_edge=int(dcfg.get("tile_edge", 320)),
            endpoint_edge=int(dcfg.get("endpoint_edge", 640)),
        )
        return demo_session.build_initial_overview(live_head_rgb=_decode_rgb_array(head) if head else None)
    except Exception as exc:
        return {"status": "unavailable", "reason": f"demo overview failed ({type(exc).__name__})"}


def _synthesis_prompt(n_demos: int) -> str:
    return (
        f"Compare the {n_demos} official demonstrations with the available live initial views. "
        "Write an episode-local summary, plan and tool sequence in plain text (380–550 words). "
        "These demonstration frames are only available now. The official instruction takes precedence.\n"
        "1. Visual evidence. Compare start, contact, pre-final, and end views. Separate unchanged setup "
        "from changes caused by manipulation. For every manipulated object, record its full demonstrated "
        "3D goal orientation (including uprightness and which side or end faces each direction), grasped "
        "surfaces and handoff faces, seating and containment depth, post-release stability, and any "
        "intermediate state later occluded. Identify uncertainties and required final arm or gripper state.\n"
        "2. Live plan. Account for shifts, mirroring, obstacles, and reachability. Choose arm assignments, "
        "grasp edges, and any handoff so asymmetric objects land in the demonstrated final 3D orientation; "
        "parallelize independent left/right sub-tasks with move_both when collision-free, keep execution "
        "concise across milestones, and include concise recovery options. Use only live observations for "
        "all poses, distances, and motions; never transcribe demonstration coordinates.\n"
        "3. Public tools. Bind each milestone to the appropriate public primitives: calibrated 3D "
        "perception and wrist close-ups, preview_move for constrained reaches, move_both for coordinated "
        "motion, pick_and_lift and place_and_retract (with appropriate approach/retract options), and "
        "match each stage's pace and contact cues to move_to(speed=...), settle_contact, or "
        "stop_on_contact=False as documented in the operating discipline; use scene_diff on unobstructed "
        "frames to verify displacement and stability. Check intermediate conditions before occlusion and "
        "final requirements after withdrawal."
    )


def run_direct_episode(
    *,
    tool_reference_body: str,
    official_instruction: str,
    execute_tool: Callable[[str, dict[str, Any]], tuple[dict[str, Any], Sequence[str]]],
    model_client: DirectResponsesClient,
    arm_tool_specs: Sequence[dict[str, Any]] | None = None,
    tool_mode: str | None = None,
    official_demo_root: Path | None = None,
    task_name: str | None = None,
    require_official_demo: bool | None = None,
    max_turns: int = 200,
    compress_images: bool = True,
    max_images: int | None = None,
    evict_count: int | None = None,
    evidence_dir: Path | None = None,
) -> EpisodeRunSummary:
    cfg = defaults()
    mode = tool_mode or cfg.get("tool_mode", "lean")
    dcfg = cfg.get("official_demo", {})
    require_demo = (
        bool(dcfg.get("required", True))
        if require_official_demo is None
        else bool(require_official_demo)
    )
    kv_cfg = cfg.get("kv_cache", {})
    lim_imgs = max_images if max_images is not None else int(kv_cfg.get("max_live_images", DEFAULT_IMAGE_BLOCK_LIMIT))
    ev_cnt = evict_count if evict_count is not None else int(kv_cfg.get("evict_live_images", DEFAULT_IMAGE_EVICT_COUNT))

    started_at = datetime.now(timezone.utc).isoformat()
    instructions = build_static_instructions(tool_reference_body)
    tools = build_responses_tools(arm_tool_specs, tool_mode=mode)

    summary = EpisodeRunSummary()
    episode_error = None
    demo_fallback_reason = None
    primary_demo_id = None
    primary_selected_by_sim = False
    eef_demo_ids: list[int] = []
    usage_log = (Path(evidence_dir) / "usage.jsonl") if evidence_dir else None
    turns_log = (Path(evidence_dir) / "turns.jsonl") if evidence_dir else None
    if evidence_dir:
        Path(evidence_dir).mkdir(parents=True, exist_ok=True)

    def _log_turn(record: dict[str, Any]) -> None:
        if turns_log is None:
            return
        entry = {"timestamp": datetime.now(timezone.utc).isoformat(), **record}
        with turns_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _decide(history, available_tools, phase):
        require_public(instructions)
        require_public(available_tools)
        require_public(history)
        items, usage = model_client.decide(
            instructions=instructions, history=history, tools=available_tools,
        )
        summary.requests_audited += 1
        summary.turns += 1
        if usage:
            summary.usage_per_turn.append(usage)
            summary.input_tokens += int(usage.get("input_tokens") or 0)
            details_in = usage.get("input_tokens_details") or {}
            summary.cached_tokens += int(details_in.get("cached_tokens") or usage.get("cached_tokens") or 0)
            summary.output_tokens += int(usage.get("output_tokens") or 0)
            details_out = usage.get("output_tokens_details") or {}
            summary.reasoning_tokens += int(details_out.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0)
            if usage_log:
                with usage_log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"turn": summary.turns, "phase": phase, "usage": usage}) + "\n")
        return items

    def _response_info():
        return {
            "model_resolved": getattr(model_client, "last_response_model", None),
            "response_id": getattr(model_client, "last_response_id", None),
        }

    try:
        if require_demo:
            if official_demo_root is None:
                demo_fallback_reason = "no official demo root configured"
                raise OfficialDemoRequiredError(
                    "Official demonstrations are required before evaluation can start: "
                    "official_demo_root is not configured (set GALBOT_OFFICIAL_DEMO_ROOT or "
                    "place demonstrations under policy/Galbot_RUA/official_demos)."
                )
            resolved_demo_root = Path(official_demo_root).expanduser().resolve()
            if not resolved_demo_root.is_dir() or not (resolved_demo_root / "data").is_dir():
                demo_fallback_reason = f"invalid official demo root: {resolved_demo_root}"
                raise OfficialDemoRequiredError(
                    "Official demonstrations are required before evaluation can start: "
                    f"expected an existing dataset directory containing data/ at {resolved_demo_root}."
                )

        init_result, initial_views = _capture_views(execute_tool)
        if _episode_ended(init_result):
            summary.finished = True
            _log_turn({"phase": "episode_end", "source": "initial_observation"})
            return summary
        initial_head = initial_views.get("cam_head.png")
        live_parts = _view_parts(initial_views, compress_images)
        summary.turn0_live_images = len(initial_views)
        overview = _official_overview(official_demo_root, task_name, official_instruction, initial_head)
        if overview.get("status") == "ok":
            summary.demos_loaded_ids = [int(x) for x in overview.get("demos_loaded_ids", [])]
            summary.demos_loaded_count = int(overview.get("demos_loaded") or len(summary.demos_loaded_ids))
            summary.demo_overview_images = len(overview.get("images_b64") or [])
            summary.demo_stages_count = int(overview.get("stages_count") or 0)
            primary_demo_id = overview.get("primary_demo_id")
            primary_selected_by_sim = bool(overview.get("primary_selected_by_sim"))
            eef_demo_ids = list(overview.get("eef_demo_ids") or [])
        else:
            demo_fallback_reason = overview.get("reason") or "no reliable match"
        _log_turn({
            "phase": "episode_start",
            "model_requested": getattr(model_client, "model", MODEL),
            "reasoning_effort": getattr(model_client, "reasoning_effort", EFFORT),
            "official_instruction": official_instruction.strip(),
            "demos_loaded_count": summary.demos_loaded_count,
            "demos_loaded_ids": summary.demos_loaded_ids,
            "demo_overview_images": summary.demo_overview_images,
            "demo_stages_count": summary.demo_stages_count,
            "primary_demo_id": primary_demo_id,
            "primary_selected_by_sim": primary_selected_by_sim,
            "eef_demo_ids": eef_demo_ids,
            "demo_fallback_reason": demo_fallback_reason,
            "initial_views": list(initial_views),
        })
        if require_demo and (
            overview.get("status") != "ok"
            or summary.demos_loaded_count < 1
            or summary.demo_overview_images < 1
        ):
            reason = demo_fallback_reason or "official demonstration overview is empty"
            raise OfficialDemoRequiredError(
                f"Official demonstrations are required before evaluation can start: {reason}"
            )

        # The execution prefix is assembled separately and never contains demonstration frames.
        prefix = build_initial_user_message(official_instruction)
        if summary.demo_overview_images:
            demo_message = build_initial_user_message(
                official_instruction,
                demo_summary_text=str(overview.get("summary_text") or ""),
                demo_images_b64=overview["images_b64"],
            )
            prompt = {"type": "input_text", "text": _synthesis_prompt(summary.demos_loaded_count)}
            synthesis = [demo_message, {"role": "user", "content": [prompt, *live_parts]}]
            try:
                comp_items = _decide(synthesis, [], "demo_synthesis")
                brief = "\n".join(
                    str(part.get("text") or "").strip()
                    for item in comp_items if item.get("type") == "message"
                    for part in item.get("content") or []
                    if isinstance(part, dict) and part.get("type") in ("output_text", "text")
                ).strip()
                if not brief:
                    demo_fallback_reason = "empty demo synthesis"
                    _log_turn({
                        "turn": summary.turns, "phase": "turn0_demo_synthesis_error",
                        "demo_frames_dropped": True, "error": demo_fallback_reason,
                    })
                    if require_demo:
                        raise OfficialDemoRequiredError(
                            "Official demonstration synthesis produced an empty brief; "
                            "aborting before evaluation."
                        )
                else:
                    require_public(brief)
                    prefix["content"].append({
                        "type": "input_text",
                        "text": (
                            "EPISODE-LOCAL SUMMARY, PLAN & TOOL ORCHESTRATION\n"
                            + brief
                            + "\n[Compute all targets from live observations, batch perception and "
                            "motion concisely, and verify contact and 3D orientation on unobstructed views.]"
                        ),
                    })
                    _log_turn({
                        "turn": summary.turns, "phase": "turn0_demo_synthesis", **_response_info(),
                        "turn0_live_images": summary.turn0_live_images,
                        "demo_frames_dropped": True, "brief_text": brief,
                    })
            except (ModelIdentityError, OfficialDemoRequiredError, ValueError, OSError):
                raise
            except Exception as exc:
                demo_fallback_reason = f"demo synthesis failed ({type(exc).__name__})"
                _log_turn({
                    "turn": summary.turns, "phase": "turn0_demo_synthesis_error",
                    "demo_frames_dropped": True, "error": demo_fallback_reason,
                })
                if require_demo:
                    raise OfficialDemoRequiredError(
                        f"Official demonstration synthesis failed ({type(exc).__name__}: {exc}); "
                        "aborting before evaluation."
                    ) from exc
            finally:
                del synthesis, demo_message
                summary.demo_frames_dropped_after_synthesis = True
        del overview
        if live_parts:
            prefix["content"].append({"type": "input_text", "text": "LIVE INITIAL SCENE (t=0)"})
            prefix["content"].extend(live_parts)

        milestones: list[dict[str, Any]] = []
        active: list[dict[str, Any]] = []
        helpers: dict[str, str] = {}
        stage_turns = consecutive_failures = 0
        finish_verified = False
        for _ in range(max_turns):
            summary.evicted_images += evict_oldest_image_block(
                active, max_images=lim_imgs, evict_count=ev_cnt
            )
            output_items = _decide([prefix, *milestones, *active], tools, "decision")
            stage_turns += 1
            active.extend(output_items)
            calls = [item for item in output_items if item.get("type") == "function_call"]
            assistant_texts = [
                str(part.get("text") or "").strip()
                for item in output_items
                if item.get("type") == "message"
                for part in (item.get("content") or [])
                if isinstance(part, dict) and part.get("type") in ("output_text", "text") and str(part.get("text") or "").strip()
            ]
            _log_turn({
                "turn": summary.turns,
                "phase": "model_decision",
                **_response_info(),
                "assistant_text": "\n".join(assistant_texts) if assistant_texts else None,
                "calls": [
                    {"name": c.get("name"), "call_id": c.get("call_id"), "arguments": c.get("arguments")}
                    for c in calls
                ],
            })
            if not calls:
                raise RuntimeError("Expected a tool call or an explicit finish from the policy")

            for call in calls:
                name = call["name"]
                call_id = call["call_id"]
                raw_args = call.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    if not isinstance(args, dict):
                        raise TypeError("expected an object")
                except (ValueError, TypeError) as exc:
                    active.append(format_tool_output(call_id, {"error": f"invalid JSON arguments: {exc}"}))
                    continue

                summary.tool_calls += 1
                images_b64 = []
                if name == "commit_stage":
                    image_count = _count_images_in_items(active)
                    if len(calls) != 1:
                        result_payload = {"error": "Call commit_stage separately from robot operations."}
                    elif args.get("outcome") not in ("completed", "aborted_retry") or not all(
                        isinstance(args.get(key), str) and args[key].strip()
                        for key in ("stage_name", "physical_state", "next_focus")
                    ):
                        result_payload = {"error": "Supply the stage name, outcome, physical state and next focus."}
                    elif not _stage_ready(args, stage_turns, image_count):
                        result_payload = {
                            "status": "commit_stage_deferred",
                            "message": f"Only {stage_turns} turns and {image_count} images. Continue this stage.",
                        }
                    else:
                        text = _format_stage_commit_text(summary.stage_commits_total + 1, args)
                        require_public(text)
                        result_payload, snapshot = _stage_snapshot(execute_tool, helpers, compress_images)
                        if snapshot is not None:
                            summary.stage_commits_total += 1
                            summary.stage_commits_aborted += int(args["outcome"] == "aborted_retry")
                            milestones.append({"role": "user", "content": [{"type": "input_text", "text": text}]})
                            _log_turn({
                                "phase": "commit_stage_applied", "turn": summary.turns, "call_id": call_id,
                                "stage": summary.stage_commits_total, "outcome": args["outcome"],
                                "dropped_images": image_count, "stage_turns": stage_turns,
                                "fresh_views": result_payload["images"], "helpers_preserved": len(helpers),
                                "workspace": snapshot["content"][0]["text"],
                            })
                            active = [snapshot]
                            stage_turns = consecutive_failures = 0
                            break
                    summary.stage_commits_rejected += 1
                elif name == "finish":
                    if not finish_verified and args.get("status", "success") not in ("failure", "stuck"):
                        finish_verified = True
                        summary.finish_verification_triggered = True
                        result_payload, images_b64 = _verify_finish(execute_tool, initial_head)
                    else:
                        result_payload, images_b64 = execute_tool(name, args)
                elif name == "python":
                    result_payload, images_b64 = execute_tool(name, args)
                    if not _episode_ended(result_payload):
                        if "exception" not in result_payload and "error" not in result_payload:
                            _extract_python_defs(str(args.get("code") or ""), helpers)
                        consecutive_failures = consecutive_failures + 1 if _is_physical_failure_output(result_payload) else 0
                        _stage_notice(
                            result_payload, stage_turns,
                            _count_images_in_items(active) + len(images_b64), consecutive_failures,
                        )
                else:
                    result_payload = {"error": "Only python, commit_stage and finish are available."}

                active.append(
                    format_tool_output(
                        call_id,
                        result_payload,
                        images_b64,
                        compress_images=compress_images,
                    )
                )
                _log_turn({
                    "turn": summary.turns,
                    "phase": "tool_result",
                    "name": name,
                    "call_id": call_id,
                    "result": _sanitize_public_value(result_payload),
                    "images_count": len(images_b64),
                })
                if _episode_ended(result_payload) or (
                    name == "finish" and result_payload.get("status") != "finish_verification_required"
                    and "error" not in result_payload
                ):
                    summary.finished = True
                    return summary
    except Exception as exc:
        episode_error = type(exc).__name__
        if isinstance(exc, ValueError):
            summary.public_boundary_pass = False
        _log_turn({"phase": "episode_error", "error_type": type(exc).__name__, **_response_info()})
        raise
    finally:
        if evidence_dir:
            manifest = {
                "protocol": "RoboDojo Agent Track",
                "benchmark": BENCHMARK,
                "episode_error": episode_error,
                "benchmark_commit": OFFICIAL_DATASET_COMMIT,
                "model_requested": getattr(model_client, "model", MODEL),
                **_response_info(),
                "unidentified_responses": getattr(model_client, "unidentified_responses", 0),
                "stage_commits": summary.stage_commits_total,
                "aborted_stages": summary.stage_commits_aborted,
                "deferred_stages": summary.stage_commits_rejected,
                "primary_demo_id": primary_demo_id,
                "primary_selected_by_sim": primary_selected_by_sim,
                "eef_demo_ids": eef_demo_ids,
                "model_drift_detected": bool(getattr(model_client, "model_drift_detected", False)),
                "observed_response_models": list(getattr(model_client, "observed_response_models", [])),
                "reasoning_effort": getattr(model_client, "reasoning_effort", EFFORT),
                "tool_mode": mode,
                "started_at": started_at,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "turns": summary.turns,
                "tool_calls": summary.tool_calls,
                "requests_audited": summary.requests_audited,
                "public_boundary_pass": summary.public_boundary_pass,
                "test_time_demo_dataset": f"{OFFICIAL_DATASET_ID}@{OFFICIAL_DATASET_COMMIT}" if summary.demo_overview_images > 0 else None,
                "demo_fallback_reason": demo_fallback_reason,
                "demo_overview_images": summary.demo_overview_images,
                "demo_stages_count": summary.demo_stages_count,
                "demos_loaded_count": summary.demos_loaded_count,
                "demos_loaded_ids": summary.demos_loaded_ids,
                "turn0_live_images": summary.turn0_live_images,
                "demo_frames_dropped_after_synthesis": summary.demo_frames_dropped_after_synthesis,
                "mid_episode_demo_inspection": summary.mid_episode_demo_inspection,
                "finish_verification_triggered": summary.finish_verification_triggered,
                "input_tokens": summary.input_tokens,
                "cached_tokens": summary.cached_tokens,
                "kv_cache_hit_rate": round(summary.kv_cache_hit_rate, 4),
                "output_tokens": summary.output_tokens,
                "reasoning_tokens": summary.reasoning_tokens,
            }
            (Path(evidence_dir) / "audit-manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

    return summary
