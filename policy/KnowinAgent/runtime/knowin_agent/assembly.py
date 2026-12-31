"""Assembles a complete clean-room episode kit (Runtime, ProgramSession, Tools, Workspace)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Any, Optional

from knowin_agent.agents.tools import ToolDispatcher
from knowin_agent.backends.base import RobotBackend
from knowin_agent.core.recorder import RunRecorder
from knowin_agent.perception.services import default_services
from knowin_agent.perception.types import DepthSource, Segmenter
from knowin_agent.program.session import ProgramSession
from knowin_agent.runtime.engine import RobotRuntime
from knowin_agent.workspace.layout import EpisodeWorkspace


@dataclass
class EpisodeKit:
    config: dict[str, Any]
    backend: RobotBackend
    runtime: RobotRuntime
    session: ProgramSession
    tools: ToolDispatcher
    workspace: EpisodeWorkspace
    recorder: RunRecorder

    def cleanup_episode_local(self) -> None:
        self.session.cleanup_episode_local()
        self.workspace.cleanup()


def assemble(
    config: dict[str, Any],
    run_dir: Path,
    *,
    backend: RobotBackend,
    segmenter: Optional[Segmenter] = None,
    depth_source: Optional[DepthSource] = None,
    recorder: Optional[RunRecorder] = None,
) -> EpisodeKit:
    """Build a self-contained zero-knowledge episode kit bound to ``backend``."""
    run_path = Path(run_dir)
    rec = recorder if recorder is not None else RunRecorder(run_path)

    perc_cfg = config.get("perception") or {}
    deploy_cfg = config.get("deployment") or {}
    switches = config.get("switches") or {}
    ablation_no_depth = bool(config.get("ablation_no_moge3")) or (
        (os.environ.get("KNOWIN_AGENT_DEPTH_MODE") or "").strip().lower() == "none"
    )
    depth_mode = "none" if ablation_no_depth else str(
        perc_cfg.get("depth") or switches.get("perception.depth") or "service"
    ).strip().lower()
    sam3_url = perc_cfg.get("sam3_url") or deploy_cfg.get("sam3_url")
    depth_url = perc_cfg.get("depth_url") or deploy_cfg.get("depth_url")
    if segmenter is None:
        seg_svc, dep_svc = default_services(
            sam3_url=sam3_url,
            depth_url=depth_url,
            depth_mode=depth_mode,
        )
        segmenter = seg_svc
        if depth_source is None and depth_mode != "none":
            depth_source = dep_svc
    elif depth_mode == "none":
        depth_source = None

    demo_root = (
        perc_cfg.get("demo_video_root")
        or config.get("demo_video_root")
        or deploy_cfg.get("demo_video_root")
        or os.environ.get("KNOWIN_AGENT_DEMO_VIDEO_ROOT")
    )

    limits = config.get("limits") or {}
    wall_s = float(limits.get("wall_seconds", 10800.0))
    max_exec = int(limits.get("max_executions", 240))
    image_side = int(config.get("image_side", 640))

    runtime = RobotRuntime(
        backend=backend,
        segmenter=segmenter,
        depth_source=depth_source,
        recorder=rec,
        run_dir=run_path,
        demo_root=demo_root,
        budget_mode="enforce",
        wall_window=(time.time(), wall_s),
    )
    session = ProgramSession(runtime, recorder=rec)
    tools = ToolDispatcher(
        runtime,
        session,
        recorder=rec,
        image_side=image_side,
        max_executions=max_exec,
    )
    workspace = EpisodeWorkspace(
        run_path / "workspace",
        detailed_instruction=backend.detailed_instruction() or backend.instruction(),
    )
    return EpisodeKit(
        config=dict(config),
        backend=backend,
        runtime=runtime,
        session=session,
        tools=tools,
        workspace=workspace,
        recorder=rec,
    )
