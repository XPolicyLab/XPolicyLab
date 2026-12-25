"""Wiring helper that assembles the engine, sandbox session, tool router, and scratch dir."""

from __future__ import annotations

import dataclasses as dc
import os
import time
from pathlib import Path
from typing import Any

from e5prit_rua.core.engine.controller import ManipulationEngine
from e5prit_rua.core.link.artifacts import ScratchSpace, TelemetryLogger
from e5prit_rua.core.link.wam_client import RemoteWamClient, WamActionProvider
from e5prit_rua.core.ops.registry import CodeExecSession
from e5prit_rua.core.orchestrator.tool_router import McpToolRouter
from e5prit_rua.core.robot.schema import EnvInterface
from e5prit_rua.core.vision.http_clients import build_vision_providers
from e5prit_rua.core.vision.models import DepthProvider, MaskProvider

_DEPTH_ENV_KEY = "E5PRIT_RUA_DEPTH_MODE"
_DEMO_ENV_KEY = "E5PRIT_RUA_DEMO_VIDEO_ROOT"
_DISABLED_DEMO_VALUES = frozenset({"none", "off", "0", "false"})
_PREVIEW_BASE_SUBDIRS = ((), ("RoboDojo",), ("data",), ("data", "RoboDojo"))


def _is_regular_dir(path: Path) -> bool:
    return not path.is_symlink() and path.is_dir()


def _dir_has_mp4(directory: Path) -> bool:
    try:
        for entry in directory.iterdir():
            if entry.is_symlink():
                continue
            if entry.is_file() and entry.suffix.lower() == ".mp4":
                return True
            if entry.is_dir() and _dir_has_mp4(entry):
                return True
    except OSError:
        return False
    return False


def _has_preview_mp4s(root: Path) -> bool:
    if not _is_regular_dir(root):
        return False
    for parts in _PREVIEW_BASE_SUBDIRS:
        base = root
        valid_base = True
        for part in parts:
            base = base / part
            if not _is_regular_dir(base):
                valid_base = False
                break
        if not valid_base:
            continue
        try:
            entries = sorted(base.iterdir())
        except OSError:
            continue
        for scenario_dir in entries:
            if not _is_regular_dir(scenario_dir):
                continue
            arx_dir = scenario_dir / "arx_x5"
            if not _is_regular_dir(arx_dir):
                continue
            pv_dir = arx_dir / "preview_video"
            if _is_regular_dir(pv_dir) and _dir_has_mp4(pv_dir):
                return True
    return False


def _resolve_depth_mode(
    cfg: dict[str, Any],
    vision_cfg: dict[str, Any],
    flag_cfg: dict[str, Any],
) -> str:
    env_flag = (os.environ.get(_DEPTH_ENV_KEY) or "").strip().lower()
    if bool(cfg.get("ablation_no_moge3")) or env_flag == "none":
        return "none"
    raw = vision_cfg.get("depth") or flag_cfg.get("perception.depth") or "service"
    return str(raw).strip().lower()


def _init_vision_backends(
    vision_cfg: dict[str, Any],
    endpoint_cfg: dict[str, Any],
    mode: str,
    seg_impl: MaskProvider | None,
    dep_impl: DepthProvider | None,
) -> tuple[MaskProvider, DepthProvider | None]:
    if seg_impl is not None:
        active_dep = None if mode == "none" else dep_impl
        return seg_impl, active_dep
    seg_ep = vision_cfg.get("sam3_url") or endpoint_cfg.get("sam3_url")
    dep_ep = vision_cfg.get("depth_url") or endpoint_cfg.get("depth_url")
    built_seg, built_dep = build_vision_providers(sam3_url=seg_ep, depth_url=dep_ep, depth_mode=mode)
    chosen_dep = None if mode == "none" else (dep_impl if dep_impl is not None else built_dep)
    return built_seg, chosen_dep


def _find_clip_directory(
    cfg: dict[str, Any],
    vision_cfg: dict[str, Any],
    endpoint_cfg: dict[str, Any],
) -> Any:
    for candidate in (
        vision_cfg.get("demo_video_root"),
        cfg.get("demo_video_root"),
        endpoint_cfg.get("demo_video_root"),
        os.environ.get(_DEMO_ENV_KEY),
    ):
        if candidate is None:
            continue
        text = str(candidate).strip()
        if not text:
            continue
        if text.lower() in _DISABLED_DEMO_VALUES:
            return None
        return candidate
    pkg_parent = Path(__file__).resolve().parents[3]
    seen: set[Path] = set()
    for default_root in (
        pkg_parent / "weights" / "preview_videos",
        pkg_parent / "policy" / "E5prit_RUA" / "weights" / "preview_videos",
    ):
        if default_root in seen:
            continue
        seen.add(default_root)
        if _has_preview_mp4s(default_root):
            return str(default_root)
    return None


@dc.dataclass
class SessionBundle:
    """Groups every live subsystem constructed for a single rollout."""

    config: dict[str, Any]
    backend: EnvInterface
    engine: ManipulationEngine
    session: CodeExecSession
    tools: McpToolRouter
    workspace: ScratchSpace
    recorder: TelemetryLogger

    def cleanup_episode_local(self) -> None:
        """Release transient session state and scratch files created by this rollout."""
        self.session.cleanup_episode_local()
        self.workspace.cleanup()


def build_session(
    config: dict[str, Any],
    run_dir: Path,
    *,
    backend: EnvInterface,
    segmenter: MaskProvider | None = None,
    depth_source: DepthProvider | None = None,
    recorder: TelemetryLogger | None = None,
    wam_provider: WamActionProvider | None = None,
) -> SessionBundle:
    """Construct vision clients, engine, sandbox session, MCP router, and scratch space."""
    output_root = Path(run_dir)
    telemetry = recorder or TelemetryLogger(output_root)
    vision_cfg = config.get("perception") or {}
    endpoint_cfg = config.get("deployment") or {}
    flag_cfg = config.get("switches") or {}
    cap_cfg = config.get("limits") or {}
    wam_cfg = dict(config.get("wam4d") or {})

    mode = _resolve_depth_mode(config, vision_cfg, flag_cfg)
    active_seg, active_dep = _init_vision_backends(vision_cfg, endpoint_cfg, mode, segmenter, depth_source)
    clip_root = _find_clip_directory(config, vision_cfg, endpoint_cfg)

    active_wam = wam_provider
    if active_wam is None and bool(wam_cfg.get("enabled", False)) and wam_cfg.get("url"):
        active_wam = RemoteWamClient(
            str(wam_cfg["url"]),
            timeout_s=float(wam_cfg.get("timeout_s", 8.0)),
        )

    duration_s = float(cap_cfg.get("wall_seconds", 10800.0))
    exec_budget = int(cap_cfg.get("max_executions", 240))
    thumb_px = int(config.get("image_side", 640))

    coordinator = ManipulationEngine(
        backend,
        active_seg,
        active_dep,
        recorder=telemetry,
        run_dir=output_root,
        demo_root=clip_root,
        harness_dir=config.get("harness_dir"),
        budget_mode="enforce",
        wall_window=(time.time(), duration_s),
        wam_provider=active_wam,
        wam_cfg=wam_cfg,
    )
    exec_session = CodeExecSession(coordinator, recorder=telemetry)
    router = McpToolRouter(
        coordinator,
        exec_session,
        recorder=telemetry,
        image_side=thumb_px,
        max_executions=exec_budget,
    )
    prompt_text = backend.detailed_instruction() or backend.instruction()
    scratch = ScratchSpace(output_root / "workspace", detailed_instruction=prompt_text)
    return SessionBundle(
        config=dict(config),
        backend=backend,
        engine=coordinator,
        session=exec_session,
        tools=router,
        workspace=scratch,
        recorder=telemetry,
    )
