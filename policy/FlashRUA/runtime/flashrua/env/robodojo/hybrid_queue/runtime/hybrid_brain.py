"""Hybrid Coding-Agent Brain (`--agent-mode hybrid`) for Frontier Multimodal Reasoning Models.

Combines:
- Persistent episode-local AST-sandboxed Python execution (`exec_python`) with the typed
  6-DoF + dual-arm + calibrated multi-view visual-geometry `robot` SDK.
- Native OpenAI Responses API tool calling (`gpt-6.3-astra-max`, full `reasoning.effort`).
- Sliding multimodal image window (always pins Turn 1 + latest N turns' images so context stays crisp).
- Optional official public RGB preview-video tools (`inspect_demo`, `compare_with_demo_goal`),
  strictly disabled by default and ALWAYS disabled on Open tasks.
- Zero-oracle, zero-history adversarial Visual Critic (`finish_audit`) gating `finish`.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import random
import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx
from PIL import Image

from ..providers.responses import ResponsesStreamProvider, _normalize_responses_url
from ..telemetry import Telemetry
from .brain import RunResult
from .demo_preview import DemoPreviewStore
from .finish_audit import run_finish_audit
from .sandbox import EpisodeSandbox

_HYBRID_SYSTEM_PROMPT = """\
You are an embodied robotics coding agent controlling a dual-arm ARX-X5 robot.
You operate strictly from calibrated RGB cameras (cam_head, cam_left_wrist, cam_right_wrist) and robot proprioception.

## Embodiment & Coordinate Conventions
- World frame: `-X` left, `+X` right, `+Y` forward across the table, `-Y` toward the robot bases, `+Z` up, table surface `z=0.765m`.
- Left arm base `(-0.30, -0.45, 0.765)` reaches roughly `x in [-0.70, +0.10]`; right arm base `(+0.30, -0.45, 0.765)` reaches roughly `x in [-0.10, +0.70]`.
- `rpy_deg = [roll, pitch, yaw]` is relative to straight-down (`-Z`):
  * `[0, 0, 0]` = gripper pointing straight down (`-Z`), jaw opening along `±X`.
  * `pitch = +90` = gripper pointing horizontally forward (`+Y`).
  * `roll` = lateral tilt; `yaw` = rotation around world `+Z` (CCW from above).
- Gripper open ratio: `0.0` = closed, `1.0` = fully open.

## Workflow & Engineering Discipline
1. **Understand the task before acting**:
   - Read the Official Task Specification carefully to identify every required object relation, orientation, count, and whether arms must return to their initial poses.
   - If `inspect_demo` is available, you may call `inspect_demo(episode_idx=0)` to inspect the official public RGB demonstration video for reference. Never assume fixed coordinates from a demonstration; ground all targets from live cameras and calibrated 3D geometry.
2. **Code + Vision in `exec_python` (persistent episode namespace)**:
   Preloaded: `robot`, `observe`, `replay`, `display`, `np`, `cv2`, `Image`, `ImageDraw`, `math`.
   - **Zero-step perception & visual inspection**:
     * `obs = robot.observe()` -> dict with `'head'`, `'left_wrist'`, `'right_wrist'` (HxWx3 uint8 RGB), `'left'`, `'right'` poses/grippers/held, `'scene'` (SAM3 3D detections), `'step'`, `'table_z'`.
     * `robot.sam3(prompt)` -> open-vocabulary SAM3 + calibrated 3D grounding on live cam_head.
     * `robot.depth_head()` -> calibrated metric camera-Z depth map (480x640, Depth-Anything-V2-Metric).
     * `robot.map_measure(target, radius=0.08)` / `robot.map_opening(target, radius=0.075)` -> persistent 3D point-cloud map queries (target = `'o1:1'` or `[x,y]`): returns 3D `z_top`, `bbox`, 2D/3D PCA geometry (`principal_yaw_deg`, `grasp_yaw_deg`, `oriented_xy_span_m`, `aspect_xy`, `tilt_from_vertical_deg`), and hollow container rim/opening center `[cx, cy, rim_z]`.
     * `robot.check_clearance(arm, waypoints, payload_radius=0.032, ignore_xy=None)` -> 0-step swept-path 3D obstacle/payload clearance check returning `suggested_transit_z`.
     * `robot.stereo_scan(cam='left_wrist'|'right_wrist')` -> runs two-view dense stereo (FoundationStereo) on recent posed wrist frames to fuse dense 3D surfels into the metric map.
     * `robot.measure_3d(u_px, v_px, cam='head', z_plane=None)` -> 3D world `[x, y, z]` for any pixel.
     * `robot.triangulate(u1, v1, u2, v2, cam1='head', cam2='left_wrist', frame1_idx=None, frame2_idx=None)` -> two-view ray triangulation.
     * `robot.world_to_pixel(xyz, cam='head')` / `robot.overlay_3d({'name': [x,y,z]}, cam='head')` -> project 3D points onto head/wrist images to verify visually via `display()` before moving.
     * Reusable zero-step CV helpers: `crop_zoom`, `stack_grid`, `find_color_blobs`, `find_circles`, `diff_frames`.
     * `robot.replay(frame_idx, camera='head')` / `robot.num_frames()` -> inspect earlier recorded frames in the current episode.
   - **Motion & Manipulation**:
     * Guarded high-level primitives:
       `robot.pick('o1:1' or [x,y,z], yaw_deg=None, servo=False, arm=None)`
       `robot.pick_side('o1:1' or [x,y,z], pitch_deg=None, arm=None)` (axial pre-grasp backoff + horizontal entry for side-grasping upright objects)
       `robot.place('o2:1' or [x,y,z], yaw_deg=None, arm=None)`
       `robot.tool_offset(arm, tip_xyz)` (0 steps: returns `offset = tip_xyz - grip_xyz` for a held tool working end or spout)
       `robot.pour('o2:1' or [x,y,z_rim], deg=135.0, l_mouth=None, arm=None)` (yaw-aware wrist pour)
       `robot.pour_trajectory(arm, rim_xyz, spout_offset_xyz=(0,0,0), clearance_m=0.018, tilt_axis='roll'|'pitch', tilt_deg=140.0, hold_steps=32)` (rigid-body spout-pivoted pouring trajectory keeping the spout aligned over `rim_xyz`)
       `robot.press('o1:1', count=1)`, `robot.push(x1,y1,x2,y2,z=0.79)`
       `robot.pick_and_place(src, dst, arm=None, pick_yaw_deg=None, place_yaw_deg=None)`
       `robot.tap_points(arm, pts_xyz, hover_m=0.05, rpy_deg=None, speed='fast', stop_on_contact=True)` (hover-descend-retract sequential tapping/contact with fast downward stroke and contact soft-stop)
       `robot.home('both'|'left'|'right')`
       `robot.wait(steps=20, record_stride=5, filmstrip=True)` (advances simulation while recording replay frames)
     * Direct 6-DoF & dual-arm primitives:
       `robot.find_feasible_pose(arm, [x,y,z], rpy_deg=None, yaw_candidates=None, allow_jaw_flip=True)` (0-step local 6-DoF IK neighborhood solver: returns nearest feasible `rpy_deg` without spending extra LLM turns guessing orientations)
       `robot.move_to(arm, [x,y,z], rpy_deg=[roll,pitch,yaw], speed='fast'|'normal'|'slow', strict=False, dry_run=False, auto_ori=False)` (set `auto_ori=True` to fall back to `find_feasible_pose` automatically when exact orientation is unreachable)
       `robot.move_by(arm, dx=0, dy=0, dz=0, frame='world'|'tcp', speed='fast'|'normal'|'slow', dry_run=False)`
       `robot.rotate_by(arm, droll=0, dpitch=0, dyaw=0, speed='fast'|'normal'|'slow', dry_run=False)`
       `robot.set_gripper(arm, open_ratio, steps=8)`
       `robot.get_joints(arm)` / `robot.fk(arm, q_rad=None)` / `robot.move_joints(arm, q_rad, speed='normal', dry_run=False)` / `robot.rotate_joint(arm, joint_idx, delta_deg, speed='slow', dry_run=False)`
       `robot.execute_trajectory([{'left': {'pos': [x,y,z], 'rpy_deg': ..., 'gripper': ...}, 'right': {...}}], speed='fast'|'normal'|'slow', dry_run=False)`
       `robot.help(method_name=None)` (prints signatures/docstrings of all `robot.*` methods)
3. **General Manipulation & Action-Queue Discipline**:
   - **Program complete sub-sequences in one `exec_python` call**: combine local feasibility search (`find_feasible_pose` or `dry_run=True`) and execution (`if sol['ok']: robot.move_to(...)`) in the **same** Python script instead of spending one LLM turn on `dry_run` and another turn to move. Chain free-space transit, approach, grasp/release, and retract into a coherent script whenever intermediate camera feedback is not needed.
   - **Use local IK search instead of multi-turn guessing**: when a 6-DoF pose hits IK limits, call `robot.find_feasible_pose(...)` (or `move_to(..., auto_ori=True)`) to solve orientation feasibility locally in 0 simulation steps rather than probing angles one LLM turn at a time.
   - **Prefer purpose-built primitives over manual micro-stepping**: use `robot.tool_offset(arm, tip_xyz)` + `robot.pour_trajectory(...)` for spout-pivoted pouring, `robot.tap_points(..., speed='fast')` for crisp hover-strike-retract tapping, and `robot.map_measure()` PCA geometry (`grasp_yaw_deg`, `tilt_from_vertical_deg`) to align grasps cleanly with elongated or rotated objects.
   - Choose grasps that leave the functional end (tip, spout, edge, or mating face) unobstructed and aligned for the required insertion, pouring, hanging, or placement.
   - Maintain 3D clearance around obstacles, neighboring standing objects, and the idle arm (retract the idle arm when working in tight spaces; never drop held objects mid-air if an inter-arm collision occurs).
   - Before closing a lid/container or calling `finish`, visually inspect every placed or inserted object from an unobstructed overhead or side wrist close-up (not solely from an occluded head view) to confirm full seating inside its slot/recess and proper 3D uprightness/orientation.
   - Use close-up wrist views to verify grasp alignment, object orientation, and stable seating before releasing or closing lids/mechanisms.
   - Be economical with both LLM turns and simulation steps: use `speed='fast'` for free-space transits, avoid unnecessary waits on static scenes, and use `display()` sparingly (combine crops side-by-side via `stack_grid` before displaying).
   - This is an autonomous live episode with no human operator and no scene reset: never ask for a reset; always recover physically via `exec_python` or conclude via `finish`.
4. **Before calling `finish`**:
   - Re-read every clause of the Official Task Specification and verify visually from live cameras (and `compare_with_demo_goal()` if available).
   - If returning home is required, call `robot.home('both')` and verify visually before calling `finish(summary)`.
   - Print concise summaries rather than large arrays.
"""


@dataclass
class HybridBrainConfig:
    api_url: str
    api_key: str
    model: str = "gpt-6.3-astra-max"
    reasoning_effort: str = "high"
    reasoning_escalation_effort: str = "max"
    max_output_tokens: int = 16384
    max_turns: int = 80
    max_seconds: float = 5400.0
    image_horizon: int = 2
    enable_finish_audit: bool = True
    finish_audit_max_calls: int = 2
    finish_audit_thinking: str = "high"
    demo_dir: str = ""
    request_timeout_s: float = 300.0
    max_uncached_input_tokens: int = 0
    kv_cache_mode: str = "auto"  # "on" (batch-prune for KV cache), "off" (prune every turn), or "auto"
    max_total_images: int = 0  # 0 = message-count trigger only (reactive 400 self-heal); >0 = proactive total input_image cap (e.g. 44)


def _png_to_data_url(png_bytes: bytes, *, max_w: int = 640, max_h: int = 640, jpeg_quality: int = 82) -> str:
    """Re-encode PNG bytes to compact JPEG data URL with strict WxH bounding (eliminates tall-grid vision spikes)."""
    try:
        with Image.open(io.BytesIO(png_bytes)) as im:
            rgb = im.convert("RGB")
            bw = max_w if max_w > 0 else rgb.width
            bh = max_h if max_h > 0 else rgb.height
            if rgb.width > bw or rgb.height > bh:
                rgb.thumbnail((bw, bh), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _build_tools_schema(has_demo: bool) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "name": "exec_python",
            "description": "Execute Python code in the persistent episode robotics sandbox using preloaded `robot`, `np`, `cv2`, `Image`, `display`, `observe`, `replay`. Returns stdout, motion receipts, live state, and any displayed images.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python source code to run in the episode sandbox."},
                },
                "required": ["code"],
            },
        },
        {
            "type": "function",
            "name": "finish",
            "description": "Declare the task complete after visually verifying every requirement (and returning home if required). Subject to independent visual audit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Concise summary of verified completion."},
                },
                "required": ["summary"],
            },
        },
    ]
    if has_demo:
        tools.extend(
            [
                {
                    "type": "function",
                    "name": "inspect_demo",
                    "description": "Inspect the official public RoboDojo RGB preview video for this task (0 sim steps). Returns an 8-frame chronological RGB contact sheet, or zooms into [start_pct, end_pct].",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "episode_idx": {"type": "integer", "default": 0},
                            "start_pct": {"type": "number", "default": 0.0},
                            "end_pct": {"type": "number", "default": 100.0},
                            "num_frames": {"type": "integer", "default": 8},
                        },
                    },
                },
                {
                    "type": "function",
                    "name": "compare_with_demo_goal",
                    "description": "Render a side-by-side comparison of live cam_head against the official preview video terminal goal frame (t=100%) at 0 sim steps.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "episode_idx": {"type": "integer", "default": 0},
                        },
                    },
                },
            ]
        )
    return tools


def _prune_old_images(items: list[dict[str, Any]], *, keep_recent_user_turns: int = 3) -> list[dict[str, Any]]:
    """Keep Turn-1 user images pinned + images from the latest N user/tool turns, stripping middle images."""
    img_item_indices = [
        i
        for i, it in enumerate(items)
        if it.get("role") == "user"
        and isinstance(it.get("content"), list)
        and any(p.get("type") == "input_image" for p in it["content"])
    ]
    if len(img_item_indices) <= keep_recent_user_turns + 1:
        return items
    keep_set = {img_item_indices[0]} | set(img_item_indices[-keep_recent_user_turns:])
    out: list[dict[str, Any]] = []
    for i, it in enumerate(items):
        if i in keep_set or i not in img_item_indices:
            out.append(it)
            continue
        new_content = [p for p in it["content"] if p.get("type") != "input_image"]
        if not new_content:
            new_content = [{"type": "input_text", "text": "[earlier turn images omitted to conserve context]"}]
        out.append({**it, "content": new_content})
    return out


class HybridCodingBrain:
    """Responses-API native tool-calling coding agent for RoboDojo Absolute-SOTA mode."""

    def __init__(
        self,
        *,
        executor: Any,
        robot_sdk: Any,
        config: HybridBrainConfig,
        telemetry: Telemetry | None = None,
    ) -> None:
        self.executor = executor
        self.robot_sdk = robot_sdk
        self.cfg = config
        self.telemetry = telemetry
        self.sandbox = EpisodeSandbox(robot_sdk)
        self.demo_store = DemoPreviewStore(config.demo_dir, getattr(executor, "task_name", ""))
        self._url = _normalize_responses_url(config.api_url)
        fb_url = str(os.environ.get("FLASHRUA_FALLBACK_API_URL", "") or "").strip()
        self._fallback_url = _normalize_responses_url(fb_url) if fb_url else ""
        self._fallback_api_key = str(os.environ.get("FLASHRUA_FALLBACK_API_KEY", "") or "").strip() or config.api_key
        self._http_timeout = httpx.Timeout(
            connect=15.0,
            read=min(120.0, max(30.0, float(config.request_timeout_s))),
            write=30.0,
            pool=15.0,
        )
        self._http_client = self._make_http_client()
        self._critic_provider = ResponsesStreamProvider(
            model=config.model,
            base_url=config.api_url,
            api_key=config.api_key,
            thinking_mode=config.finish_audit_thinking,
            timeout_s=config.request_timeout_s,
        )
        mode = str(getattr(config, "kv_cache_mode", "auto") or "auto").strip().lower()
        if mode not in ("on", "off", "auto"):
            mode = "auto"
        self._effective_kv_cache: bool = (mode != "off")
        self._zero_cache_turns: int = 0
        self._prompt_cache_key: str = f"flashrua-{uuid.uuid4().hex[:16]}"

    def _make_http_client(self) -> httpx.Client:
        return httpx.Client(trust_env=False, timeout=self._http_timeout)

    def _reset_http_client(self) -> None:
        try:
            self._http_client.close()
        except Exception:
            pass
        self._http_client = self._make_http_client()

    def _log(self, event: str, **kw: Any) -> None:
        if self.telemetry is not None:
            self.telemetry.event(event, **kw)

    @staticmethod
    def _count_input_images(items: list[dict[str, Any]]) -> int:
        total = 0
        for it in items:
            if it.get("role") == "user" and isinstance(it.get("content"), list):
                for p in it["content"]:
                    if isinstance(p, dict) and p.get("type") == "input_image":
                        total += 1
        return total

    def _compact_images_in_place(
        self,
        items: list[dict[str, Any]],
        *,
        trigger_images: int = 10,
        keep_recent: int = 2,
        max_total_images: int = 0,
    ) -> None:
        """Prune old images IN PLACE by message window and/or optional total input_image cap."""
        img_idxs = [
            i
            for i, it in enumerate(items)
            if it.get("role") == "user"
            and isinstance(it.get("content"), list)
            and any(p.get("type") == "input_image" for p in it["content"])
        ]
        over_msgs = len(img_idxs) >= max(trigger_images, keep_recent + 2)
        over_total = (max_total_images > 0) and (self._count_input_images(items) > max_total_images) and (len(img_idxs) > 1)
        if not over_msgs and not over_total:
            return
        keep_set = {img_idxs[0]} | set(img_idxs[-keep_recent:])
        for i in img_idxs:
            if i in keep_set:
                continue
            new_content = [p for p in items[i]["content"] if p.get("type") != "input_image"]
            if not new_content:
                new_content = [{"type": "input_text", "text": "[earlier turn images omitted to conserve context]"}]
            items[i] = {**items[i], "content": new_content}
        # Hard cap guard when max_total_images > 0 (never drop the latest message's images)
        if max_total_images > 0 and self._count_input_images(items) > max_total_images:
            latest_idx = img_idxs[-1]
            for i in img_idxs[:-1]:
                if self._count_input_images(items) <= max_total_images:
                    break
                if i == latest_idx:
                    continue
                new_content = [p for p in items[i]["content"] if p.get("type") != "input_image"]
                if not new_content:
                    new_content = [{"type": "input_text", "text": "[earlier turn images omitted to conserve context]"}]
                items[i] = {**items[i], "content": new_content}

    def _compact_old_tool_outputs_in_place(self, items: list[dict[str, Any]], *, keep_recent: int = 2) -> None:
        """In non-KV-cache mode, trim stale Scene Tables and long stdout from older turns (keeps full receipts & latest state)."""
        fco_idxs = [i for i, it in enumerate(items) if it.get("type") == "function_call_output"]
        if len(fco_idxs) > keep_recent:
            for i in fco_idxs[:-keep_recent]:
                raw = items[i].get("output")
                if not isinstance(raw, str) or len(raw) < 350:
                    continue
                try:
                    d = json.loads(raw)
                except Exception:
                    continue
                if not isinstance(d, dict):
                    continue
                changed = False
                if "state" in d and d["state"] != "[omitted]":
                    d["state"] = "[omitted]"
                    changed = True
                so = d.get("stdout")
                if isinstance(so, str) and len(so) > 240:
                    d["stdout"] = so[:220] + "... [trimmed]"
                    changed = True
                if changed:
                    items[i] = {**items[i], "output": json.dumps(d, ensure_ascii=False)}
        # Also trim stale post-tool Scene Table text in older user observation messages (keep Turn 1 + latest N)
        obs_idxs = [
            i
            for i, it in enumerate(items)
            if i > 0
            and it.get("role") == "user"
            and isinstance(it.get("content"), list)
            and any(
                p.get("type") == "input_text" and str(p.get("text", "")).startswith("[Turn ")
                for p in it["content"]
            )
        ]
        if len(obs_idxs) > keep_recent:
            for i in obs_idxs[:-keep_recent]:
                new_c = []
                changed = False
                for p in items[i]["content"]:
                    if p.get("type") == "input_text" and "Scene Table:" in str(p.get("text", "")):
                        first_line = str(p["text"]).splitlines()[0]
                        new_c.append({"type": "input_text", "text": first_line + " [stale state omitted]"})
                        changed = True
                    else:
                        new_c.append(p)
                if changed:
                    items[i] = {**items[i], "content": new_c}

    def _call_responses(
        self,
        input_items: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        effort_override: str | None = None,
    ) -> dict[str, Any]:
        if getattr(self, "_effective_kv_cache", True):
            trig = max(40, self.cfg.image_horizon + 36)
        else:
            trig = self.cfg.image_horizon + 2
        self._compact_images_in_place(
            input_items,
            trigger_images=trig,
            keep_recent=self.cfg.image_horizon,
            max_total_images=max(0, int(getattr(self.cfg, "max_total_images", 0) or 0)),
        )
        if not getattr(self, "_effective_kv_cache", True):
            self._compact_old_tool_outputs_in_place(input_items, keep_recent=self.cfg.image_horizon)
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "instructions": _HYBRID_SYSTEM_PROMPT,
            "input": input_items,
            "tools": tools,
            "tool_choice": "auto",
            "max_output_tokens": int(self.cfg.max_output_tokens),
            "stream": True,
        }
        if getattr(self, "_effective_kv_cache", True) and getattr(self, "_prompt_cache_key", ""):
            payload["prompt_cache_key"] = self._prompt_cache_key
        effort = (effort_override or self.cfg.reasoning_effort or "").strip().lower()
        if effort and effort != "off":
            payload["reasoning"] = {"effort": effort}
        body = json.dumps(payload).encode("utf-8")
        last_exc: Exception | None = None
        max_attempts = 10
        retryable_codes = (408, 429, 500, 502, 503, 504, 520, 522, 524)
        user_agent = os.environ.get("FLASHRUA_USER_AGENT", "FlashRUA/1.0")
        image_cap_recovered = False
        for attempt in range(max_attempts):
            use_fallback = bool(self._fallback_url) and (attempt >= 3) and (attempt % 2 == 1)
            target_url = self._fallback_url if use_fallback else self._url
            target_key = self._fallback_api_key if use_fallback else self.cfg.api_key
            headers = {
                "Authorization": f"Bearer {target_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "User-Agent": user_agent,
            }
            try:
                completed_resp: dict[str, Any] | None = None
                done_items: list[dict[str, Any]] = []
                with self._http_client.stream("POST", target_url, headers=headers, content=body) as resp:
                    if resp.status_code != 200:
                        err_txt = resp.read().decode("utf-8", errors="replace")[:400]
                        if (
                            resp.status_code == 400
                            and "maximum number of images" in err_txt.lower()
                            and not image_cap_recovered
                            and attempt < (max_attempts - 1)
                        ):
                            image_cap_recovered = True
                            self._compact_images_in_place(
                                input_items,
                                trigger_images=1,
                                keep_recent=self.cfg.image_horizon,
                                max_total_images=42,
                            )
                            payload["input"] = input_items
                            body = json.dumps(payload).encode("utf-8")
                            self._log("hybrid_image_cap_compact", remaining_images=self._count_input_images(input_items))
                            continue
                        last_exc = RuntimeError(f"HTTP {resp.status_code}: {err_txt}")
                        is_transient_billing = resp.status_code == 403 and (
                            "insufficient balance" in err_txt.lower() or "billing_error" in err_txt.lower()
                        )
                        if (resp.status_code in retryable_codes or is_transient_billing) and attempt < (max_attempts - 1):
                            base_delay = (8.0 * (attempt + 1)) if is_transient_billing else (2.0 * (2 ** min(attempt, 5)))
                            delay = min(45.0, base_delay) * random.uniform(0.8, 1.2)
                            self._log("hybrid_http_retry", attempt=attempt + 1, status=resp.status_code, delay_s=round(delay, 2), fallback=use_fallback)
                            self._reset_http_client()
                            time.sleep(delay)
                            continue
                        raise last_exc
                    for raw_line in resp.iter_lines():
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        data_s = line[5:].strip()
                        if not data_s or data_s == "[DONE]":
                            break
                        try:
                            ev = json.loads(data_s)
                        except Exception:
                            continue
                        ev_type = ev.get("type")
                        if ev_type == "response.output_item.done" and isinstance(ev.get("item"), dict):
                            done_items.append(ev["item"])
                        elif ev_type in ("response.completed", "response.incomplete") and isinstance(ev.get("response"), dict):
                            completed_resp = ev["response"]
                        elif ev_type in ("error", "response.failed"):
                            raise RuntimeError(f"Responses SSE error: {ev}")
                if completed_resp is not None and (completed_resp.get("output") or not done_items):
                    return completed_resp
                if done_items:
                    return {"output": done_items}
                raise RuntimeError("Responses SSE stream closed without completion event")
            except RuntimeError as exc:
                last_exc = exc
                msg = str(exc)
                # Non-retryable client HTTP errors (400/401/404 etc.) fail immediately
                if msg.startswith("HTTP ") and not any(f"HTTP {c}:" in msg for c in retryable_codes):
                    raise
                if attempt < (max_attempts - 1):
                    delay = min(45.0, 2.0 * (2 ** min(attempt, 5))) * random.uniform(0.8, 1.2)
                    self._log("hybrid_http_retry", attempt=attempt + 1, error=msg[:160], delay_s=round(delay, 2), fallback=use_fallback)
                    self._reset_http_client()
                    time.sleep(delay)
                    continue
                raise
            except (httpx.TransportError, httpx.TimeoutException, OSError) as exc:
                last_exc = exc
                if attempt < (max_attempts - 1):
                    delay = min(45.0, 2.0 * (2 ** min(attempt, 5))) * random.uniform(0.8, 1.2)
                    self._log("hybrid_http_retry", attempt=attempt + 1, error=f"{type(exc).__name__}: {str(exc)[:140]}", delay_s=round(delay, 2), fallback=use_fallback)
                    self._reset_http_client()
                    time.sleep(delay)
                    continue
                raise
        raise last_exc or RuntimeError("Responses API call failed")

    def _live_images_content(
        self,
        extra_imgs: list[tuple[str, bytes]] | None = None,
        *,
        include_live_cameras: bool = True,
    ) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = []
        if include_live_cameras:
            f = self.executor.ring.newest()
            if f is not None and f.agentview_png:
                parts.append({"type": "input_text", "text": "[Image: live cam_head (with 10cm world grid & SoM badges)]"})
                parts.append({"type": "input_image", "image_url": _png_to_data_url(f.agentview_png, max_w=512)})
            if f is not None and f.wrist_png:
                parts.append({"type": "input_text", "text": "[Image: live cam_left_wrist | cam_right_wrist]"})
                parts.append({"type": "input_image", "image_url": _png_to_data_url(f.wrist_png, max_w=512)})
        for cap, png in (extra_imgs or [])[:2]:
            parts.append({"type": "input_text", "text": f"[Image: {cap}]"})
            parts.append({"type": "input_image", "image_url": _png_to_data_url(png, max_w=640, max_h=640)})
        return parts

    def _state_summary_text(self) -> str:
        ex = self.executor
        snap = ex.live_scene()
        scene_lines = "\n".join(snap.lines()) if snap.elements else "(no SAM3 objects scanned yet)"
        return (
            f"Action step: {ex._sim_step()}\n"
            f"{ex.status_note()}\n"
            f"Scene Table:\n{scene_lines}"
        )

    def run_sync(self, task: str) -> RunResult:
        t0 = time.monotonic()
        self._prompt_cache_key = f"flashrua-{uuid.uuid4().hex[:16]}"
        res = RunResult(status="max_turns")
        ex = self.executor
        f0 = ex.ring.newest()
        initial_head_png = f0.agentview_png if f0 is not None else None
        demo_goal_png = self.demo_store.goal_frame_png(0) if self.demo_store.available else None
        tools = _build_tools_schema(self.demo_store.available)

        det = str(getattr(ex, "detailed_instruction", "") or "").strip()
        init_text = (
            f"TASK: {task}\n"
            + (f"\nOFFICIAL TASK SPECIFICATION:\n{det}\n" if det else "")
            + f"\nDemo preview videos available: {len(self.demo_store.videos)} (call `inspect_demo()` first if >0).\n"
            + f"\n{self._state_summary_text()}"
        )
        init_parts: list[dict[str, Any]] = [{"type": "input_text", "text": init_text}]
        extra0 = ex.pop_extra_pngs()
        init_parts.extend(self._live_images_content([(f"init_extra_{i}", p) for i, p in enumerate(extra0)]))
        input_items: list[dict[str, Any]] = [{"role": "user", "content": init_parts}]

        finish_audits = 0
        last_audit_step = -1
        liveness_retries = 0
        last_liveness_step = -1
        noop_liveness_rejects = 0
        demo_inspect_calls = 0
        max_demo_inspect_calls = 3
        escalate_next_turn = True

        zero_step_streak = 0
        no_tool_streak = 0
        tok_totals = {"input": 0, "cached": 0, "output": 0, "reasoning": 0, "total": 0}
        try:
            for turn in range(1, int(self.cfg.max_turns) + 1):
                res.turns = turn
                if ex.is_episode_end():
                    res.status = "episode_end"
                    break
                if (time.monotonic() - t0) > float(self.cfg.max_seconds):
                    res.status = "timeout"
                    break
                uncached_so_far = max(0, tok_totals["input"] - tok_totals["cached"])
                if self.cfg.max_uncached_input_tokens > 0 and uncached_so_far >= int(self.cfg.max_uncached_input_tokens):
                    self._log("hybrid_budget_fuse", turn=turn, uncached_tokens=uncached_so_far, limit=int(self.cfg.max_uncached_input_tokens))
                    res.status = "token_budget"
                    break

                turn_effort = (
                    self.cfg.reasoning_escalation_effort
                    if (turn <= 2 or escalate_next_turn)
                    else self.cfg.reasoning_effort
                )
                escalate_next_turn = False
                self._log("hybrid_turn_start", turn=turn, step=ex._sim_step(), effort=turn_effort)
                resp = self._call_responses(input_items, tools, effort_override=turn_effort)
                usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else None
                if usage:
                    in_t = int(usage.get("input_tokens") or 0)
                    ca_t = int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
                    out_t = int(usage.get("output_tokens") or 0)
                    rs_t = int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)
                    tot_t = int(usage.get("total_tokens") or (in_t + out_t))
                    tok_totals["input"] += in_t
                    tok_totals["cached"] += ca_t
                    tok_totals["output"] += out_t
                    tok_totals["reasoning"] += rs_t
                    tok_totals["total"] += tot_t
                    if str(self.cfg.kv_cache_mode).strip().lower() == "auto" and self._effective_kv_cache and turn >= 2 and in_t >= 2048:
                        if ca_t == 0:
                            self._zero_cache_turns += 1
                            if self._zero_cache_turns >= 2:
                                self._effective_kv_cache = False
                                self._log("hybrid_kv_cache_auto_off", turn=turn)
                        else:
                            self._zero_cache_turns = 0
                    self._log(
                        "hybrid_usage",
                        turn=turn,
                        input_tokens=in_t,
                        cached_tokens=ca_t,
                        output_tokens=out_t,
                        reasoning_tokens=rs_t,
                        total_tokens=tot_t,
                    )
                output_items = resp.get("output") or []

                # Append model outputs (reasoning + function_calls + assistant messages) cleanly
                func_calls: list[dict[str, Any]] = []
                text_notes: list[str] = []
                for it in output_items:
                    itype = it.get("type")
                    if itype == "function_call":
                        func_calls.append(it)
                        input_items.append(
                            {
                                "type": "function_call",
                                "call_id": it["call_id"],
                                "name": it["name"],
                                "arguments": it.get("arguments", "{}"),
                            }
                        )
                    elif itype == "message":
                        msg_texts: list[str] = []
                        for c in it.get("content") or []:
                            if c.get("type") in ("output_text", "text") and c.get("text"):
                                txt_c = str(c["text"])
                                text_notes.append(txt_c)
                                msg_texts.append(txt_c)
                        if msg_texts:
                            input_items.append(
                                {
                                    "role": "assistant",
                                    "content": [{"type": "output_text", "text": "\n".join(msg_texts)}],
                                }
                            )

                if not func_calls:
                    no_tool_streak += 1
                    self._log("hybrid_no_tool_call", turn=turn, streak=no_tool_streak, text=" ".join(text_notes)[:300])
                    if no_tool_streak >= 4:
                        res.status = "no_tool_stall"
                        break
                    input_items.append(
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": (
                                        "This is an autonomous live robot episode with NO human operator and NO scene reset. "
                                        "You MUST call `exec_python` to continue/recover the task or call `finish` to conclude."
                                    ),
                                }
                            ],
                        }
                    )
                    continue
                no_tool_streak = 0

                finished_now = False
                pending_visuals: list[tuple[str, bytes]] = []
                did_physical = False

                for fc in func_calls:
                    name = str(fc.get("name", ""))
                    call_id = str(fc.get("call_id", ""))
                    try:
                        args = json.loads(fc.get("arguments") or "{}")
                        if not isinstance(args, dict):
                            args = {}
                    except Exception:
                        args = {}

                    if name == "exec_python":
                        code = str(args.get("code") or "")
                        res.commands_parsed += 1
                        res.commands_dispatched += 1
                        exec_res = self.sandbox.execute(code)
                        if exec_res.steps_executed > 0:
                            did_physical = True
                            zero_step_streak = 0
                        else:
                            zero_step_streak += 1
                        if (
                            not exec_res.ok
                            or any("fault" in r or "arrival_error" in r for r in exec_res.receipts)
                            or (exec_res.steps_executed == 0 and any("ik_failed" in r for r in exec_res.receipts))
                        ):
                            escalate_next_turn = True
                        pending_visuals.extend(exec_res.displayed_images)
                        for extra_p in ex.pop_extra_pngs():
                            pending_visuals.append(("extra_view", extra_p))
                        out_payload = {
                            "ok": exec_res.ok,
                            "steps_executed": exec_res.steps_executed,
                            "receipts": exec_res.receipts,
                            "stdout": exec_res.stdout,
                            "error": exec_res.error,
                            "state": self._state_summary_text(),
                        }
                        if zero_step_streak >= 4:
                            out_payload["stall_warning"] = (
                                f"{zero_step_streak} consecutive 0-step turns! Stop probing/inspecting — "
                                "call robot.help() if unsure about any method signature, then execute concrete "
                                "robot motion NOW (or call finish() if all requirements are already satisfied)."
                            )
                        self._log(
                            "hybrid_exec",
                            turn=turn,
                            ok=exec_res.ok,
                            steps=exec_res.steps_executed,
                            n_receipts=len(exec_res.receipts),
                            receipts=[str(rc)[:140] for rc in exec_res.receipts[:8]],
                            n_imgs=len(exec_res.displayed_images),
                            err=(exec_res.error or "")[:200],
                        )
                        input_items.append(
                            {
                                "type": "function_call_output",
                                "call_id": call_id,
                                "output": json.dumps(out_payload, ensure_ascii=False),
                            }
                        )
                    elif name == "inspect_demo":
                        if demo_inspect_calls >= max_demo_inspect_calls:
                            input_items.append(
                                {
                                    "type": "function_call_output",
                                    "call_id": call_id,
                                    "output": json.dumps(
                                        {
                                            "ok": False,
                                            "description": f"Demo inspection cap ({max_demo_inspect_calls} calls) reached. Ground targets on live cameras via exec_python and act now.",
                                        }
                                    ),
                                }
                            )
                            continue
                        demo_inspect_calls += 1
                        ep_idx = int(args.get("episode_idx", 0))
                        s_pct = float(args.get("start_pct", 0.0))
                        e_pct = float(args.get("end_pct", 100.0))
                        n_fr = int(args.get("num_frames", 8))
                        png, desc = self.demo_store.inspect_timeline(
                            episode_idx=ep_idx, start_pct=s_pct, end_pct=e_pct, num_frames=n_fr
                        )
                        if png is not None:
                            pending_visuals.append((f"official_demo_ep{ep_idx}_{int(s_pct)}to{int(e_pct)}pct", png))
                        self._log("hybrid_inspect_demo", turn=turn, call=demo_inspect_calls, ep=ep_idx, s_pct=s_pct, e_pct=e_pct, got=png is not None)
                        input_items.append(
                            {
                                "type": "function_call_output",
                                "call_id": call_id,
                                "output": json.dumps({"ok": png is not None, "description": desc, "calls_remaining": max_demo_inspect_calls - demo_inspect_calls}),
                            }
                        )
                    elif name == "compare_with_demo_goal":
                        ep_idx = int(args.get("episode_idx", 0))
                        live_rgb = ex._raw_cam_rgb("cam_head")
                        png = self.demo_store.compare_with_live(live_rgb, episode_idx=ep_idx) if live_rgb is not None else None
                        if png is not None:
                            pending_visuals.append((f"live_vs_demo_goal_ep{ep_idx}", png))
                        input_items.append(
                            {
                                "type": "function_call_output",
                                "call_id": call_id,
                                "output": json.dumps(
                                    {
                                        "ok": png is not None,
                                        "note": "Side-by-side Live vs Official Demo Goal attached." if png else "No demo video available.",
                                    }
                                ),
                            }
                        )
                    elif name == "finish":
                        summary = str(args.get("summary") or "done")
                        if ex.is_episode_end():
                            input_items.append({"type": "function_call_output", "call_id": call_id, "output": json.dumps({"accepted": True})})
                            res.status = "episode_end"
                            res.summary = summary
                            finished_now = True
                            break
                        cur_step = int(ex._sim_step())
                        if (
                            self.cfg.enable_finish_audit
                            and finish_audits < int(self.cfg.finish_audit_max_calls)
                            and cur_step != last_audit_step
                            and turn < int(self.cfg.max_turns)
                        ):
                            finish_audits += 1
                            last_audit_step = cur_step
                            f_now = ex.ring.newest()
                            p_now = ex.live_proprio()
                            sc_now = ex.live_scene()
                            audit_res = asyncio.run(
                                run_finish_audit(
                                    self._critic_provider,
                                    task=task,
                                    detailed_instruction=det,
                                    summary=summary,
                                    initial_head_png=initial_head_png,
                                    live_head_png=f_now.agentview_png if f_now else None,
                                    live_wrist_png=f_now.wrist_png if f_now else None,
                                    scene_text="\n".join(sc_now.lines()) or "(empty)",
                                    proprio_text=ex.status_note(),
                                    sim_step=cur_step,
                                    thinking_mode=self.cfg.finish_audit_thinking,
                                    max_tokens=4096,
                                    demo_goal_png=demo_goal_png,
                                )
                            )
                            self._log(
                                "hybrid_finish_audit",
                                turn=turn,
                                call=finish_audits,
                                passed=audit_res.passed,
                                confidence=audit_res.confidence,
                                failed_clauses=list(audit_res.failed_clauses),
                                evidence=audit_res.visual_evidence[:240],
                                fix_plan=audit_res.fix_plan[:240],
                            )
                            if not audit_res.passed:
                                escalate_next_turn = True
                                input_items.append(
                                    {
                                        "type": "function_call_output",
                                        "call_id": call_id,
                                        "output": json.dumps(
                                            {
                                                "accepted": False,
                                                "audit_feedback": audit_res.to_feedback(),
                                                "failed_clauses": list(audit_res.failed_clauses),
                                                "fix_plan": audit_res.fix_plan,
                                            },
                                            ensure_ascii=False,
                                        ),
                                    }
                                )
                                continue
                        # Standard environment liveness check via official is_episode_end()
                        if (
                            self.cfg.enable_finish_audit
                            and not ex.is_episode_end()
                            and turn < int(self.cfg.max_turns)
                        ):
                            delta_steps = (cur_step - last_liveness_step) if last_liveness_step >= 0 else 999999
                            if last_liveness_step >= 0 and delta_steps < 15 and noop_liveness_rejects < 2:
                                noop_liveness_rejects += 1
                                escalate_next_turn = True
                                self._log("hybrid_env_active_noop_reject", turn=turn, step=cur_step, delta_steps=delta_steps)
                                input_items.append(
                                    {
                                        "type": "function_call_output",
                                        "call_id": call_id,
                                        "output": json.dumps(
                                            {
                                                "accepted": False,
                                                "env_active_note": (
                                                    f"[ENV STILL ACTIVE - NO PHYSICAL ADJUSTMENT DETECTED] Only {delta_steps} simulation steps ran since the last check. "
                                                    "Arms are already home; merely waiting, nudging joints, or re-calling home() will not resolve an unmet object condition. "
                                                    "Move a wrist camera close to inspect every manipulated object from an unobstructed angle "
                                                    "(re-open any closed lid/container if interior seating or orientation is occluded), "
                                                    "perform a real physical adjustment, return home, and call finish() again."
                                                ),
                                            },
                                            ensure_ascii=False,
                                        ),
                                    }
                                )
                                continue
                            if liveness_retries < 2:
                                liveness_retries += 1
                                last_liveness_step = cur_step
                                escalate_next_turn = True
                                self._log("hybrid_env_active_retry", turn=turn, step=cur_step, retry=liveness_retries)
                                input_items.append(
                                    {
                                        "type": "function_call_output",
                                        "call_id": call_id,
                                        "output": json.dumps(
                                            {
                                                "accepted": False,
                                                "env_active_note": (
                                                    f"[ENV STILL ACTIVE] The episode has not ended yet ({ex.status_note()}). "
                                                    "If both arms are already at home with open grippers, the unmet requirement is a physical object state "
                                                    "(NOT home-joint tolerance - do NOT merely wait, nudge joints, or re-call home()). "
                                                    "Move a wrist camera to an unobstructed close-up view to inspect every manipulated object's "
                                                    "seating inside slots/recesses, 3D uprightness/orientation (`map_measure()`), alignment, and closure flushness "
                                                    "(re-open a closed lid/container to verify interior placement if occluded), "
                                                    "perform a substantive physical repair, return home, and call finish() again."
                                                ),
                                            },
                                            ensure_ascii=False,
                                        ),
                                    }
                                )
                                continue
                        input_items.append({"type": "function_call_output", "call_id": call_id, "output": json.dumps({"accepted": True})})
                        res.status = "done"
                        res.summary = summary
                        finished_now = True
                        break
                    else:
                        input_items.append(
                            {
                                "type": "function_call_output",
                                "call_id": call_id,
                                "output": json.dumps({"error": f"unknown tool {name!r}"}),
                            }
                        )

                if finished_now or ex.is_episode_end():
                    break

                # Attach updated live cameras ONLY when physical steps ran; on 0-step turns attach ONLY new custom/demo visuals!
                if did_physical or pending_visuals:
                    vis_parts: list[dict[str, Any]] = [
                        {"type": "input_text", "text": f"[Turn {turn} post-tool observation]\n{self._state_summary_text()}"}
                    ]
                    vis_parts.extend(
                        self._live_images_content(pending_visuals, include_live_cameras=did_physical)
                    )
                    input_items.append({"role": "user", "content": vis_parts})
        except Exception as exc:
            res.status = "error"
            res.error = f"{type(exc).__name__}: {str(exc)[:300]}"
            self._log("hybrid_error", error=res.error)
        finally:
            self.sandbox.clear()
            try:
                self._http_client.close()
            except Exception:
                pass

        if ex.is_episode_end() and res.status not in ("done", "error"):
            res.status = "episode_end"
        res.wall_s = round(time.monotonic() - t0, 3)
        res.sim_steps = int(ex._sim_step())
        self._log("hybrid_done", status=res.status, turns=res.turns, steps=res.sim_steps, wall_s=res.wall_s, tokens=tok_totals)
        return res
