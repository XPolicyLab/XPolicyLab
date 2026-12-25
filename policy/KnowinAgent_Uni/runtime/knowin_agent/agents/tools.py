"""MCP tool schema definitions and host-side dispatcher."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Optional

from knowin_agent.agents.context import encode_jpeg_b64, format_live_context, live_camera_images_b64
from knowin_agent.agents.finish_audit import pre_finish_audit
from knowin_agent.core.recorder import RunRecorder, json_safe
from knowin_agent.program.session import ProgramSession
from knowin_agent.program.skill_compiler import SkillCompilationError
from knowin_agent.runtime.engine import RobotRuntime


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "exec",
        "description": "Execute a Python program in the episode-local robotics sandbox using preloaded SDK primitives and registered episode skills.",
        "inputSchema": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python source code to execute."}},
            "required": ["code"],
        },
    },
    {
        "name": "inspect_task_demo",
        "description": "Inspect official RGB preview demo videos for the current task (0 native action ticks). Returns a role-symmetric event blueprint and visual contact cards.",
        "inputSchema": {
            "type": "object",
            "properties": {"episode_idx": {"type": "integer", "default": 0}},
        },
    },
    {
        "name": "zoom_task_demo",
        "description": "Extract high-resolution frames across a percentage interval [start_pct, end_pct] of an official preview demo video (0 native action ticks).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "start_pct": {"type": "number"},
                "end_pct": {"type": "number"},
                "camera": {"type": "string", "default": "auto"},
                "episode_idx": {"type": "integer", "default": 0},
                "num_frames": {"type": "integer", "default": 6},
            },
            "required": ["start_pct", "end_pct"],
        },
    },
    {
        "name": "compare_with_demo_goal",
        "description": "Render a zero-oracle side-by-side comparison of live cameras against the official preview demo's terminal goal frame (t=100%) plus proprioceptive state (0 native action ticks).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "focus_camera": {"type": "string", "default": "head"},
                "crop_xyxy": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
            },
        },
    },
    {
        "name": "synthesize_episode_skill",
        "description": "Compile and register a parameterized episode-local Python skill in memory (destroyed at episode end; no hardcoded 3D coordinates allowed).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "summary": {"type": "string"},
                "phases": {"type": "array", "items": {"type": "string"}},
                "invariants": {"type": "array", "items": {"type": "string"}},
                "verification_gates": {"type": "array", "items": {"type": "string"}},
                "code": {"type": "string"},
            },
            "required": ["name", "summary", "phases", "invariants", "verification_gates", "code"],
        },
    },
    {
        "name": "zoom_view",
        "description": "Magnify a region [x0, y0, x1, y1] of a live camera with a labeled native [u, v] pixel grid, optional 3D world-point projections, and automatic axis-aligned de-skewed previews for skewed planar objects/symbols (0 native action ticks).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "camera": {"type": "string"},
                "crop_xyxy": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                "zoom": {"type": "integer", "default": 4},
                "grid_step": {"type": "integer", "default": 20},
                "de_skew": {"type": "boolean", "default": True},
                "world_points": {
                    "type": "array",
                    "description": "Optional 3D world points [x,y,z] or {'xyz':[x,y,z],'label':'...'} projected onto the crop.",
                },
            },
            "required": ["camera", "crop_xyxy"],
        },
    },
    {
        "name": "api_reference",
        "description": "Read concise documentation for 'api', 'manipulation', 'playbooks', or 'recovery' (0 native action ticks).",
        "inputSchema": {
            "type": "object",
            "properties": {"topic": {"type": "string", "enum": ["api", "manipulation", "playbooks", "recovery"], "default": "manipulation"}},
        },
    },
    {
        "name": "finish",
        "description": "Declare the episode finished after live visual and proprioceptive verification.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "outcome": {"type": "string", "enum": ["completed", "failed"], "default": "completed"},
                "summary": {"type": "string"},
            },
            "required": ["outcome", "summary"],
        },
    },
]


class ToolDispatcher:
    """Routes MCP tool calls to ``RobotRuntime`` and ``ProgramSession`` with bounded execution limits."""

    def __init__(
        self,
        runtime: RobotRuntime,
        session: ProgramSession,
        *,
        recorder: Optional[RunRecorder] = None,
        image_side: int = 640,
        max_executions: int = 70,
    ) -> None:
        self.rt = runtime
        self.session = session
        self.recorder = recorder
        self.image_side = int(image_side)
        self.max_executions = int(max_executions)
        self.finished: bool = False
        self.finish_report: Optional[dict[str, Any]] = None
        self.decisions: int = 0

    def tool_schemas(self) -> list[dict[str, Any]]:
        return list(TOOL_SCHEMAS)

    def dispatch(self, name: str, arguments: dict[str, Any], *, role: str = "task") -> dict[str, Any]:
        started = time.monotonic()
        tick_before = int(self.rt.tick)
        self.decisions += 1
        args = dict(arguments or {})
        ok = True
        images_b64: list[str] = []
        result_obj: Any = {}

        try:
            if name == "exec":
                if self.session.executions >= self.max_executions:
                    ok = False
                    result_obj = {"status": "execution_limit_reached", "max_executions": self.max_executions}
                else:
                    code = str(args.get("code") or "")
                    receipt, diag_paths = self.session.execute(code)
                    result_obj = receipt
                    ok = bool(receipt["ok"])
                    # Attach compact stitched live plate whenever the robot moved (or no diagnostic overlay was created).
                    moved = int(self.rt.tick) > tick_before
                    valid_diags = [p for p in diag_paths[-4:] if p.is_file()]
                    if moved or not valid_diags:
                        images_b64.extend(
                            live_camera_images_b64(
                                self.rt,
                                max_side=self.image_side,
                                save_prefix=f"{self.rt.tick:04d}_{self.rt.obs.obs_id}",
                            )
                        )
                    for p in valid_diags:
                        images_b64.append(encode_jpeg_b64(p, max_side=max(self.image_side, 768)))
            elif name == "inspect_task_demo":
                out_dir = (self.rt.run_dir / "images") if self.rt.run_dir else Path("/tmp/knowin_agent_demo")
                info, paths = self.rt.demo_analyzer.inspect_task_demo(
                    out_dir, episode_idx=int(args.get("episode_idx", 0))
                )
                result_obj = info
                for p in paths:
                    images_b64.append(encode_jpeg_b64(p, max_side=960))
                # Also attach Turn 1 live views so the agent immediately sees the live scene alongside the demo.
                if self.rt.tick == 0:
                    images_b64.extend(
                        live_camera_images_b64(
                            self.rt, max_side=self.image_side, save_prefix=f"{self.rt.tick:04d}_{self.rt.obs.obs_id}"
                        )
                    )
            elif name == "zoom_task_demo":
                out_dir = (self.rt.run_dir / "images") if self.rt.run_dir else Path("/tmp/knowin_agent_demo")
                info, paths = self.rt.demo_analyzer.zoom_task_demo(
                    out_dir,
                    float(args["start_pct"]),
                    float(args["end_pct"]),
                    camera=str(args.get("camera", "auto")),
                    episode_idx=int(args.get("episode_idx", 0)),
                    num_frames=int(args.get("num_frames", 6)),
                )
                result_obj = info
                for p in paths:
                    images_b64.append(encode_jpeg_b64(p, max_side=960))
            elif name == "compare_with_demo_goal":
                info, paths = self.rt.compare_with_demo_goal(
                    focus_camera=str(args.get("focus_camera", "head")),
                    crop_xyxy=args.get("crop_xyxy"),
                )
                result_obj = info
                for p in paths:
                    images_b64.append(encode_jpeg_b64(p, max_side=960))
            elif name == "synthesize_episode_skill":
                result_obj = self.session.synthesize_skill(
                    name=str(args["name"]),
                    summary=str(args["summary"]),
                    phases=list(args["phases"]),
                    invariants=list(args["invariants"]),
                    verification_gates=list(args["verification_gates"]),
                    code=str(args["code"]),
                )
            elif name == "zoom_view":
                info, path = self.rt.zoom_view(
                    str(args["camera"]),
                    args["crop_xyxy"],
                    zoom=int(args.get("zoom", 4)),
                    grid_step=int(args.get("grid_step", 20)),
                    world_points=args.get("world_points"),
                    de_skew=bool(args.get("de_skew", True)),
                )
                result_obj = info
                if path is not None and path.is_file():
                    images_b64.append(encode_jpeg_b64(path, max_side=960))
            elif name == "api_reference":
                topic = str(args.get("topic", "manipulation"))
                result_obj = {"topic": topic, "text": self.session.api.api_reference(topic)}
            elif name == "finish":
                outcome = str(args.get("outcome", "completed"))
                summary = str(args.get("summary", ""))
                audit_msg, audit_imgs = pre_finish_audit(self.rt, outcome)
                if audit_msg is not None:
                    result_obj = audit_msg
                    for p in audit_imgs:
                        images_b64.append(encode_jpeg_b64(p, max_side=960))
                else:
                    self.finished = True
                    self.finish_report = {"outcome": outcome, "summary": summary, "tick": self.rt.tick}
                    result_obj = {"status": "finished", **self.finish_report}
            else:
                ok = False
                result_obj = {"error": f"unknown tool {name!r}"}
        except (SkillCompilationError, ValueError, KeyError, TypeError) as exc:
            ok = False
            result_obj = {"error": f"{type(exc).__name__}: {exc}"}

        elapsed = time.monotonic() - started
        if self.recorder is not None:
            # Record lightweight call log (full skill code is already persisted in private/episode_skills_trace.jsonl).
            logged_args = dict(args)
            if name == "synthesize_episode_skill" and "code" in logged_args:
                logged_args["code"] = f"<persisted in private/episode_skills_trace.jsonl ({len(str(args['code']))} chars)>"
            self.recorder.record_tool_call(
                role=role,
                tool=name,
                arguments=logged_args,
                result=result_obj,
                ok=ok,
                elapsed_s=elapsed,
                tick_before=tick_before,
                tick_after=int(self.rt.tick),
                obs_id=self.rt.obs.obs_id,
            )

        episode_done = bool(self.finished or self.rt.executor.episode_over)
        return {
            "ok": ok,
            "result": json.dumps(json_safe(result_obj), ensure_ascii=False),
            "context": format_live_context(self.rt),
            "images": images_b64,
            "episode_done": episode_done,
        }
