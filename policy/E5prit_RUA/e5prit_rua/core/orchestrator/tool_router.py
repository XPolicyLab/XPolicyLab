"""MCP tool catalog and synchronous host dispatcher bridging sessions to the controller."""

from __future__ import annotations

import json as _json
from pathlib import Path as _Path
import time as _time
from typing import TYPE_CHECKING, Any, Optional

from e5prit_rua.core.link.artifacts import TelemetryLogger, to_json_value
from e5prit_rua.core.ops.sandbox import MacroValidationError
from e5prit_rua.core.orchestrator.finish_gate import evaluate_completion_gate
from e5prit_rua.core.orchestrator.prompt_ctx import encode_jpeg_b64, encode_live_views_b64, render_telemetry_block

if TYPE_CHECKING:
    from e5prit_rua.core.engine.controller import ManipulationEngine
    from e5prit_rua.core.ops.registry import CodeExecSession

MCP_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "run_code",
        "description": "Run a Python snippet inside the current episode sandbox where SDK callables and registered macros are already loaded.",
        "inputSchema": {
            "required": ["script"],
            "properties": {"script": {"description": "Python source to execute.", "type": "string"}},
            "type": "object",
        },
    },
    {
        "name": "browse_reference_clip",
        "description": "Inspect available RGB preview videos for the episode without stepping simulation and attach overview sheets.",
        "inputSchema": {
            "properties": {"clip_index": {"default": 0, "type": "integer"}},
            "type": "object",
        },
    },
    {
        "name": "sample_reference_window",
        "description": "Scrub closer frames across a [from_pct, to_pct] span of a preview video at zero tick cost.",
        "inputSchema": {
            "required": ["from_pct", "to_pct"],
            "properties": {
                "from_pct": {"type": "number"},
                "to_pct": {"type": "number"},
                "view": {"default": "auto", "type": "string"},
                "clip_index": {"default": 0, "type": "integer"},
                "frame_count": {"default": 6, "type": "integer"},
            },
            "type": "object",
        },
    },
    {
        "name": "verify_goal_visual",
        "description": "Verify and compare live camera frames against the preview clip ending frame (t=100%) alongside arm readings (costs zero ticks).",
        "inputSchema": {
            "properties": {
                "primary_view": {"default": "head", "type": "string"},
                "roi_box": {"maxItems": 4, "minItems": 4, "items": {"type": "integer"}, "type": "array"},
            },
            "type": "object",
        },
    },
    {
        "name": "register_macro",
        "description": "Register and validate a parameterized helper macro scoped to this episode; hardcoded 3D positions are disallowed and cleared at episode end.",
        "inputSchema": {
            "required": ["routine_name", "brief", "stage_list", "constraints", "check_gates", "source"],
            "properties": {
                "routine_name": {"type": "string"},
                "brief": {"type": "string"},
                "stage_list": {"items": {"type": "string"}, "type": "array"},
                "constraints": {"items": {"type": "string"}, "type": "array"},
                "check_gates": {"items": {"type": "string"}, "type": "array"},
                "source": {"type": "string"},
            },
            "type": "object",
        },
    },
    {
        "name": "magnify_view_roi",
        "description": "Inspect and magnify region [x0, y0, x1, y1] on a live frame, drawing coordinate ticks and any requested 3D projections (zero ticks).",
        "inputSchema": {
            "required": ["view", "roi_box"],
            "properties": {
                "view": {"type": "string"},
                "roi_box": {"maxItems": 4, "minItems": 4, "items": {"type": "integer"}, "type": "array"},
                "scale": {"default": 4, "type": "integer"},
                "tick_spacing": {"default": 20, "type": "integer"},
                "markers_3d": {"description": "Optional [x,y,z] coordinates or {'xyz':[x,y,z],'label':'...'} objects.", "type": "array"},
            },
            "type": "object",
        },
    },
    {
        "name": "read_ops_guide",
        "description": "Read brief documentation text for section 'contract', 'reference', 'workflows', or 'recovery' (zero ticks).",
        "inputSchema": {
            "properties": {
                "section": {"default": "reference", "enum": ["contract", "reference", "workflows", "recovery"], "type": "string"},
            },
            "type": "object",
        },
    },
    {
        "name": "complete_episode",
        "description": "Complete the current rollout once visual checks and arm telemetry confirm the result.",
        "inputSchema": {
            "required": ["status", "report"],
            "properties": {
                "status": {"default": "completed", "enum": ["completed", "failed"], "type": "string"},
                "report": {"type": "string"},
            },
            "type": "object",
        },
    },
]

_REF_FALLBACK_DIR = _Path("/tmp/e5prit_rua_ref")


class McpToolRouter:
    """Routes incoming MCP tool invocations to ``ManipulationEngine`` and ``CodeExecSession``."""

    def __init__(
        self, engine: ManipulationEngine, session: CodeExecSession, *,
        recorder: Optional[TelemetryLogger] = None, image_side: int = 640, max_executions: int = 70,
    ) -> None:
        self.engine, self.session, self.recorder = engine, session, recorder
        self.image_side, self.max_executions = int(image_side), int(max_executions)
        self.finished, self.finish_report, self.decisions = False, None, 0

    def _ref_image_dir(self) -> _Path:
        return (self.engine.run_dir / "images") if self.engine.run_dir else _REF_FALLBACK_DIR

    def _encode_paths(self, paths: list[_Path], cap: int = 960) -> list[str]:
        return [encode_jpeg_b64(fp, max_side=cap) for fp in paths]

    def _capture_live_b64(self) -> list[str]:
        stamp = f"{self.engine.tick:04d}_{self.engine.obs.obs_id}"
        return encode_live_views_b64(self.engine, max_side=self.image_side, save_prefix=stamp)

    def _handle_read_guide(self, params: dict[str, Any]) -> tuple[bool, Any, list[str]]:
        selected = str(params.get("section", "reference"))
        return True, {"section": selected, "text": self.session.api.read_ops_guide(selected)}, []

    def _handle_register_macro(self, params: dict[str, Any]) -> tuple[bool, Any, list[str]]:
        body = self.session.register_macro(
            name=str(params["routine_name"]),
            summary=str(params["brief"]),
            phases=list(params["stage_list"]),
            invariants=list(params["constraints"]),
            verification_gates=list(params["check_gates"]),
            code=str(params["source"]),
        )
        return True, body, []

    def _handle_magnify_roi(self, params: dict[str, Any]) -> tuple[bool, Any, list[str]]:
        meta, crop_path = self.engine.inspect_crop(
            str(params["view"]),
            params["roi_box"],
            zoom=int(params.get("scale", 4)),
            grid_step=int(params.get("tick_spacing", 20)),
            world_points=params.get("markers_3d"),
            queue_image=False,
        )
        b64_list = [encode_jpeg_b64(crop_path, max_side=960)] if (crop_path is not None and crop_path.is_file()) else []
        return True, meta, b64_list

    def _handle_verify_goal(self, params: dict[str, Any]) -> tuple[bool, Any, list[str]]:
        meta, out_paths = self.engine.verify_goal_visual(
            focus_camera=str(params.get("primary_view", "head")),
            crop_xyxy=params.get("roi_box"),
        )
        return True, meta, self._encode_paths(out_paths)

    def _handle_sample_ref(self, params: dict[str, Any]) -> tuple[bool, Any, list[str]]:
        meta, out_paths = self.engine.clip_analyzer.scrub_reference(
            self._ref_image_dir(),
            float(params["from_pct"]),
            float(params["to_pct"]),
            camera=str(params.get("view", "auto")),
            episode_idx=int(params.get("clip_index", 0)),
            num_frames=int(params.get("frame_count", 6)),
        )
        return True, meta, self._encode_paths(out_paths)

    def _handle_browse_ref(self, params: dict[str, Any]) -> tuple[bool, Any, list[str]]:
        meta, out_paths = self.engine.clip_analyzer.inspect_reference(
            self._ref_image_dir(),
            episode_idx=int(params.get("clip_index", 0)),
        )
        b64_list = self._encode_paths(out_paths)
        if self.engine.tick == 0:
            b64_list.extend(self._capture_live_b64())
        return True, meta, b64_list

    def _handle_complete(self, params: dict[str, Any]) -> tuple[bool, Any, list[str]]:
        verdict = str(params.get("status", "completed"))
        note = str(params.get("report", ""))
        blocker, gate_files = evaluate_completion_gate(self.engine, verdict)
        if blocker is not None:
            return True, blocker, self._encode_paths(gate_files)
        report = {"outcome": verdict, "summary": note, "tick": self.engine.tick}
        self.finished, self.finish_report = True, report
        return True, {"status": "finished", **report}, []

    def _handle_run_code(self, params: dict[str, Any], prev_tick: int) -> tuple[bool, Any, list[str]]:
        if self.session.executions >= self.max_executions:
            return False, {"status": "execution_limit_reached", "max_executions": self.max_executions}, []
        receipt, emitted = self.session.execute(str(params.get("script") or ""))
        tail_diags = [fp for fp in emitted[-4:] if fp.is_file()]
        b64_list: list[str] = []
        if int(self.engine.tick) > prev_tick or not tail_diags:
            b64_list.extend(self._capture_live_b64())
        b64_list.extend(self._encode_paths(tail_diags, cap=max(self.image_side, 768)))
        return bool(receipt["ok"]), receipt, b64_list

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Return a shallow copy of the eight supported MCP tool definitions."""
        return list(MCP_TOOL_SPECS)

    def _audit_call(
        self, *, role: str, tool_name: str, params: dict[str, Any], body: Any,
        succeeded: bool, elapsed_s: float, prev_tick: int,
    ) -> None:
        if self.recorder is None:
            return
        sanitized = dict(params)
        if tool_name == "register_macro" and "source" in sanitized:
            sanitized["source"] = f"<stored in private macro log ({len(str(params['source']))} chars)>"
        self.recorder.record_tool_call(
            role=role, tool=tool_name, arguments=sanitized, result=body,
            ok=succeeded, elapsed_s=elapsed_s, tick_before=prev_tick,
            tick_after=int(self.engine.tick), obs_id=self.engine.obs.obs_id,
        )

    def dispatch(self, name: str, arguments: dict[str, Any], *, role: str = "task") -> dict[str, Any]:
        """Execute one named MCP tool call and package JSON result, telemetry, and JPEGs."""
        if self.finished or self.engine.executor.episode_over:
            if name == "complete_episode" and self.finished:
                body = {"status": "already_finished", **(self.finish_report or {})}
                return {
                    "ok": True, "result": _json.dumps(to_json_value(body), ensure_ascii=False),
                    "context": render_telemetry_block(self.engine), "images": [],
                    "episode_done": True,
                }
            body = {"status": "session_closed", "error": "episode already finished"}
            return {
                "ok": False, "result": _json.dumps(body, ensure_ascii=False),
                "context": render_telemetry_block(self.engine), "images": [],
                "episode_done": True,
            }
        t0, prev_tick = _time.monotonic(), int(self.engine.tick)
        self.decisions += 1
        params = dict(arguments or {})
        succeeded, encoded_imgs = False, []
        body: Any

        try:
            if name == "run_code":
                succeeded, body, encoded_imgs = self._handle_run_code(params, prev_tick)
            elif name == "browse_reference_clip":
                succeeded, body, encoded_imgs = self._handle_browse_ref(params)
            elif name == "sample_reference_window":
                succeeded, body, encoded_imgs = self._handle_sample_ref(params)
            elif name == "verify_goal_visual":
                succeeded, body, encoded_imgs = self._handle_verify_goal(params)
            elif name == "register_macro":
                succeeded, body, encoded_imgs = self._handle_register_macro(params)
            elif name == "magnify_view_roi":
                succeeded, body, encoded_imgs = self._handle_magnify_roi(params)
            elif name == "read_ops_guide":
                succeeded, body, encoded_imgs = self._handle_read_guide(params)
            elif name == "complete_episode":
                succeeded, body, encoded_imgs = self._handle_complete(params)
            else:
                body = {"error": f"unknown tool {name!r}"}
        except (MacroValidationError, ValueError, KeyError, TypeError) as err:
            succeeded, body = False, {"error": f"{type(err).__name__}: {err}"}

        self._audit_call(
            role=role, tool_name=name, params=params, body=body,
            succeeded=succeeded, elapsed_s=_time.monotonic() - t0, prev_tick=prev_tick,
        )
        return {
            "ok": succeeded, "result": _json.dumps(to_json_value(body), ensure_ascii=False),
            "context": render_telemetry_block(self.engine), "images": encoded_imgs,
            "episode_done": bool(self.finished or self.engine.executor.episode_over),
        }
