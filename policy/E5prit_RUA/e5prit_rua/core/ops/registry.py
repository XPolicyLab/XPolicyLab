"""Sandbox callable namespace assembly and per-episode execution session controller."""

from __future__ import annotations

import inspect as _inspect
from pathlib import Path as _Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence

from e5prit_rua.core.ops.contact_force import ContactForceOps
from e5prit_rua.core.ops.grasp_motion import GraspMotionOps
from e5prit_rua.core.ops.sandbox import MacroValidator, Sandbox
from e5prit_rua.core.ops.spatial_math import SpatialMathOps
from e5prit_rua.core.ops.visual_servo import VisualServoOps
from e5prit_rua.core.robot.transforms import Pose

if TYPE_CHECKING:
    from e5prit_rua.core.engine.controller import ManipulationEngine
    from e5prit_rua.core.link.artifacts import TelemetryLogger

GUIDES_DIR = _Path(__file__).resolve().parent / "guides"
GUIDE_TOPICS: dict[str, str] = {
    "workflows": "workflows.md",
    "recovery": "recovery.md",
    "reference": "reference.md",
    "contract": "contract.md",
}
_GRIP_ALIASES = frozenset({"close", "closed", "grasp", "open", "opened", "pinch", "release"})
_MILESTONE_KEY_MAP: dict[str, str] = {
    "side": "arm",
    "pos_m": "xyz",
    "tol_m": "tolerance",
    "ref_frame": "frame",
    "min_steps": "min_remaining",
}


def _pick_key(mapping: Mapping[str, Any], primary: str, fallback: str, default: Any = None) -> Any:
    if primary in mapping and mapping[primary] is not None:
        return mapping[primary]
    if fallback in mapping and mapping[fallback] is not None:
        return mapping[fallback]
    return default


class CodeExecSession:
    """Owns one episode's sandbox globals, macro validator, and execution receipt tracking."""

    def __init__(self, engine: "ManipulationEngine", *, recorder: Optional["TelemetryLogger"] = None) -> None:
        self.engine, self.recorder = engine, recorder
        self.api = OpsNamespace(engine, self._lookup_macro)
        self.sandbox = Sandbox(self.api.namespace())
        self.compiler = MacroValidator(self.sandbox, recorder=recorder)
        self.executions, self._track_cursor = 0, 0

    def _lookup_macro(self, name: str) -> Optional[Callable[..., Any]]:
        item = self.compiler.get(name)
        return item.fn if item is not None else None

    def register_macro(
        self,
        *,
        name: str,
        summary: str,
        phases: list[str],
        invariants: list[str],
        verification_gates: list[str],
        code: str,
    ) -> dict[str, Any]:
        """Check and install a parameterized macro scoped strictly to the active episode."""
        return self.compiler.register(
            name=name, summary=summary, phases=phases,
            invariants=invariants, verification_gates=verification_gates, code=code,
        )

    def execute(self, code: str) -> tuple[dict[str, Any], list[_Path]]:
        """Run ``code`` inside the episode sandbox and package its receipt plus diagnostic images."""
        self.executions += 1
        self.api.begin_program()
        self.sandbox.globals["SURFACE_Z"] = self.engine.support_z

        t_before = self.engine.backend.budget().ticks_used
        self._track_cursor = len(self.engine.executor.tracks)
        res = self.sandbox.execute(code)
        t_after = self.engine.backend.budget().ticks_used
        emitted_tracks = self.engine.executor.tracks[self._track_cursor :]
        emitted_imgs = self.engine.pop_pending_images()

        payload = {
            "ok": res["ok"],
            "stop_reason": res["stop_reason"],
            "error": res["error"],
            "stdout": res["stdout"],
            "native_steps": {"before": t_before, "after": t_after, "used": max(0, t_after - t_before)},
            "calls": dict(self.api.call_counts),
            "tracks": emitted_tracks,
            "checkpoints": list(self.engine.checkpoints.log),
            "pace_status": self.engine.governor.panel(),
            "registered_macros": self.compiler.names(),
        }
        return payload, emitted_imgs

    def cleanup_episode_local(self) -> None:
        """Clear episode macros, user variables, and engine scratch memory."""
        self.compiler.clear()
        self.sandbox.reset_user_state()
        self.engine.cleanup_episode_local()


class OpsNamespace:
    """Bundles the 80 counted control/perception callables plus the calibrated ``SURFACE_Z`` scalar."""

    def __init__(
        self,
        engine: "ManipulationEngine",
        macro_lookup: Callable[[str], Optional[Callable[..., Any]]],
    ) -> None:
        self._engine = engine
        self._macro_lookup = macro_lookup
        self.call_counts: dict[str, int] = {}

        self._groups = (
            GraspMotionOps(engine),
            ContactForceOps(engine),
            SpatialMathOps(engine),
            VisualServoOps(engine),
        )
        self._raw_table = self._collect_callables()
        self._wrapped_table = {sym: self._instrument(sym, fn) for sym, fn in self._raw_table.items()}

    def _instrument(self, sym: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            self.call_counts[sym] = self.call_counts.get(sym, 0) + 1
            return fn(*args, **kwargs)

        wrapper.__name__ = sym
        wrapper.__doc__ = fn.__doc__
        try:
            wrapper.__signature__ = _inspect.signature(fn)
        except (TypeError, ValueError):
            pass
        return wrapper

    def _collect_callables(self) -> dict[str, Callable[..., Any]]:
        table: dict[str, Callable[..., Any]] = {
            "assert_milestone": self.assert_milestone,
            "bind_object": self.bind_object,
            "command_both_jaws": self.command_both_jaws,
            "command_jaw": self.command_jaw,
            "configure_end_homing": self.configure_end_homing,
            "detect_all_3d": self.detect_all_3d,
            "compare_reference_frame": self.compare_reference_frame,
            "draw_world_markers": self.draw_world_markers,
            "move_to": self.move_to,
            "drive_dual_arms": self.drive_dual_arms,
            "extract_planar_corners": self.extract_planar_corners,
            "get_obs": self.get_obs,
            "fetch_start_poses": self.fetch_start_poses,
            "find_free_spot": self.find_free_spot,
            "find_object_3d": self.find_object_3d,
            "get_pace_status": self.get_pace_status,
            "wait": self.wait,
            "inspect_op_doc": self.inspect_op_doc,
            "intersect_view_rays": self.intersect_view_rays,
            "invoke_macro": self.invoke_macro,
            "magnify_view_roi": self.magnify_view_roi,
            "mark_stage_done": self.mark_stage_done,
            "measure_object_multiview": self.measure_object_multiview,
            "measure_recess": self.measure_recess,
            "object_history": self.object_history,
            "query_arm_pose": self.query_arm_pose,
            "query_obstacle_boxes": self.query_obstacle_boxes,
            "read_ops_guide": self.read_ops_guide,
            "read_robot_telemetry": self.read_robot_telemetry,
            "render_pose_overlay": self.render_pose_overlay,
            "store_spatial_note": self.store_spatial_note,
            "verify_goal_visual": self.verify_goal_visual,
            "wam_act": self.wam_act,
            "wam_propose": self.wam_propose,
        }
        for bundle in self._groups:
            table.update(bundle.export_ops())
        return table

    def begin_program(self) -> None:
        """Clear call counts and checkpoint milestones ahead of a fresh execution."""
        self.call_counts.clear()
        self._engine.checkpoints.begin_program()

    def export_ops(self) -> dict[str, Callable[..., Any]]:
        """Return a shallow copy of all 80 instrumented SDK callables."""
        return dict(self._wrapped_table)

    def namespace(self) -> dict[str, Any]:
        """Return sandbox globals containing all 80 callables plus ``SURFACE_Z``."""
        scope: dict[str, Any] = dict(self._wrapped_table)
        scope["SURFACE_Z"] = self._engine.support_z
        return scope

    def assert_milestone(self, tag: str, check_kind: str = "mark", **kwargs: Any) -> dict[str, Any]:
        """Run a guarded milestone check (``mark``, ``native_reserve``, or ``pose``)."""
        mapped = {_MILESTONE_KEY_MAP.get(k, k): v for k, v in kwargs.items()}
        return self._engine.checkpoints.run(tag, check_kind, **mapped)

    def store_spatial_note(
        self,
        key: str,
        pos_m: Any,
        *,
        category: str = "point",
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Persist a measured coordinate or pose under ``key`` for this episode."""
        ctrl = self._engine
        return ctrl.memory.remember(key, pos_m, kind=category, meta=extra, tick=ctrl.tick, obs_id=ctrl.obs.obs_id).as_dict()

    def get_obs(self) -> Any:
        """Return the active ``Observation`` dataclass (not a dict).

        Attributes: ``.tick``, ``.obs_id``, ``.arms['left'|'right']`` (``.ee_pose``, ``.joints``,
        ``.gripper_command``, ``.gripper_opening``), ``.cameras['head'|'left_wrist'|'right_wrist']``
        (``.rgb``, ``.intrinsics``, ``.extrinsics``, ``.depth``, ``.shape``), and
        ``.detailed_instruction``.
        """
        return self._engine.obs

    def fetch_start_poses(self) -> dict[str, list[float]]:
        """Return initial flange poses ``[x, y, z, qw, qx, qy, qz]`` per arm."""
        return {aid: p.as_list() for aid, p in self._engine.governor.origin.items()}

    def query_arm_pose(self, side: str) -> dict[str, Any]:
        """Return flange pose, grasp center, joints, and grip info for ``side``."""
        ctrl = self._engine
        st = ctrl.obs.arms[side]
        grip = ctrl.motion.holding_state(side)
        out = {
            "arm": side,
            "flange_pose": st.ee_pose.as_list(),
            "grasp_xyz": [round(float(v), 4) for v in ctrl.grasp_point(side)],
            "joints": [round(float(v), 4) for v in st.joints],
        }
        out.update(grip)
        return out

    def read_robot_telemetry(self) -> dict[str, Any]:
        """Snapshot tick, observation ID, support height, and both arm states."""
        ctrl = self._engine
        sup = ctrl.support_z
        return {
            "tick": int(ctrl.tick),
            "obs_id": ctrl.obs.obs_id,
            "support_z": None if sup is None else round(float(sup), 4),
            "arms": {aid: self.query_arm_pose(aid) for aid in sorted(ctrl.obs.arms)},
        }

    def wait(self, steps: int = 5) -> dict[str, Any]:
        """Hold locked joint setpoints for ``steps`` control cycles and report scene motion MAD."""
        return self._engine.wait(ticks=steps)

    def command_jaw(
        self,
        side: str,
        opening: float | str,
        *,
        settle_cycles: int = 4,
        tag: str = "command_jaw",
    ) -> dict[str, Any]:
        """Command one gripper opening (``0.0`` closed to ``1.0`` open or semantic string)."""
        return self._engine.motion.set_gripper(side, opening, settle_steps=settle_cycles, label=tag)

    def command_both_jaws(
        self,
        openings: Mapping[str, float | str],
        *,
        settle_cycles: int = 4,
        tag: str = "command_both_jaws",
    ) -> dict[str, Any]:
        """Command left and right gripper openings synchronously."""
        return self._engine.motion.set_grippers(openings, settle_steps=settle_cycles, label=tag)

    def find_object_3d(
        self,
        prompt: str,
        *,
        view: str = "head",
        uv_px: Optional[Sequence[float]] = None,
        surface_z_m: Optional[float] = None,
        save_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Metric 3D localization with robot self-mask exclusion and multi-view alignment."""
        return self._engine.locate(
            prompt, camera=view, pixel=uv_px, support_z=surface_z_m, remember_as=save_key
        )

    def detect_all_3d(
        self,
        prompt: Optional[str] = None,
        *,
        view: str = "head",
        surface_z_m: Optional[float] = None,
        score_min: float = 0.35,
        max_hits: int = 8,
        draw_overlay: bool = True,
        key_prefix: Optional[str] = None,
    ) -> dict[str, Any]:
        """Localize all visible instances left-to-right with numbered overlay markers."""
        return self._engine.detect_all_3d(
            prompt, camera=view, support_z=surface_z_m, min_score=score_min,
            max_instances=max_hits, annotate=draw_overlay, remember_prefix=key_prefix,
        )

    def measure_object_multiview(
        self,
        prompt: str,
        *,
        view: Optional[str] = None,
        uv_px: Optional[Sequence[float]] = None,
        surface_z_m: Optional[float] = None,
        save_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Multi-view stereo-refined 3D pose estimation."""
        return self._engine.localize_stereo(
            prompt, camera=view, pixel=uv_px, support_z=surface_z_m, remember_as=save_key
        )

    def extract_planar_corners(
        self,
        prompt: str,
        *,
        view: str = "head",
        uv_px: Optional[Sequence[float]] = None,
        z_plane_m: Optional[float] = None,
        corner_cap: int = 8,
        margin_in_m: float = 0.02,
        score_min: float = 0.35,
        merge_masks: bool = False,
        draw_overlay: bool = True,
        key_prefix: Optional[str] = None,
    ) -> dict[str, Any]:
        """Extract convex corners, inset pinch points, directional extremes, and oriented box."""
        return self._engine.extract_planar_corners(
            prompt, camera=view, pixel=uv_px, plane_z=z_plane_m, max_corners=corner_cap,
            inset_m=margin_in_m, min_score=score_min, union_masks=merge_masks,
            annotate=draw_overlay, remember_prefix=key_prefix,
        )

    def find_free_spot(
        self,
        *,
        anchor_m: Any = None,
        clearance_r_m: float = 0.055,
        view: str = "head",
    ) -> dict[str, Any]:
        """Find a flat, unobstructed placement location on the calibrated support surface."""
        return self._engine.find_free_spot(near_xyz=anchor_m, radius_m=clearance_r_m, camera=view)

    def intersect_view_rays(
        self,
        ray_obs: Any = None,
        *,
        view_pairs: Any = None,
        save_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Least-squares 3D intersection of two or more calibrated ``(camera, [u, v])`` rays."""
        return self._engine.triangulate(ray_obs, views=view_pairs, remember_as=save_key)

    def measure_recess(
        self,
        prompt: str,
        *,
        view: str = "head",
        uv_px: Optional[Sequence[float]] = None,
        surface_z_m: Optional[float] = None,
    ) -> dict[str, Any]:
        """Estimate opening rim height, inner dimensions, floor observability, and recess depth.

        For multi-slot recessed containers, record an individual opening's ``rim_z`` and opening
        diameter before loading and use that ``rim_z`` as the absolute height reference to verify
        each released object actually dropped down inside its cavity rather than bridging the rim.
        """
        return self._engine.measure_recess(prompt, camera=view, pixel=uv_px, support_z=surface_z_m)

    def get_pace_status(self) -> dict[str, Any]:
        """Report current tick, origin distance, homing status, and soft pacing guidance."""
        return self._engine.governor.panel()

    def configure_end_homing(self, enabled: bool = True) -> dict[str, Any]:
        """Declare whether returning arms to episode-start poses is required before completion."""
        return self._engine.governor.set_return_required(enabled)

    def mark_stage_done(self, stage_label: str) -> dict[str, Any]:
        """Record completion of a logical manipulation stage in the episode stage tracker."""
        return self._engine.governor.subgoal_done(stage_label)

    def bind_object(self, entity_id: str, det_record: Mapping[str, Any]) -> dict[str, Any]:
        """Append one single localization snapshot under episode-local ``entity_id``."""
        return self._engine.world4d.bind_object(entity_id, det_record)

    def object_history(self, entity_id: str, max_entries: int = 4) -> dict[str, Any]:
        """Return detached copies of up to ``max_entries`` latest snapshots for ``entity_id``."""
        return self._engine.world4d.object_history(entity_id, limit=max_entries)

    def query_obstacle_boxes(self) -> list[dict[str, Any]]:
        """Summarize currently tracked 3D obstacles in the World4D state."""
        return self._engine.world4d.summary()

    def wam_propose(
        self,
        task_hint: str = "",
        *,
        sides: Sequence[str] | str | None = None,
        horizon: int = 8,
        envelope_r_m: float | None = None,
        lift_cap_m: float | None = None,
        focus_xyz: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Zero-tick kinematic/clearance dry-run over a short 4D-WAM joint action proposal."""
        return self._engine.wam.propose(
            task_hint, arms=sides, max_steps=horizon, funnel_radius_m=envelope_r_m,
            max_lift_m=lift_cap_m, contact_target_xyz=focus_xyz,
        )

    def wam_act(
        self,
        task_hint: str = "",
        *,
        sides: Sequence[str] | str | None = None,
        horizon: int = 8,
        permit_open: bool = False,
        envelope_r_m: float | None = None,
        lift_cap_m: float | None = None,
        focus_xyz: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Execute one short guarded 4D-WAM sequence with live re-screening and abort guards."""
        return self._engine.wam.act(
            task_hint, arms=sides, max_steps=horizon, allow_release=permit_open,
            funnel_radius_m=envelope_r_m, max_lift_m=lift_cap_m, contact_target_xyz=focus_xyz,
        )

    def read_ops_guide(self, section: str = "reference") -> str:
        """Read markdown reference text for ``contract``, ``reference``, ``workflows``, or ``recovery``."""
        slug = str(section).strip().lower()
        if slug not in GUIDE_TOPICS:
            raise ValueError(f"unsupported guide topic {section!r}; expected one of {sorted(GUIDE_TOPICS)}")
        return (GUIDES_DIR / GUIDE_TOPICS[slug]).read_text(encoding="utf-8")

    def inspect_op_doc(self, op_ref: Any = None) -> str:
        """Format signature and docstring for one callable/macro, or list every callable name."""
        if op_ref is None:
            keys = sorted(self._wrapped_table)
            return f"Available callables ({len(keys)}): {', '.join(keys)}"
        if isinstance(op_ref, str):
            obj = self._wrapped_table.get(op_ref) or self._macro_lookup(op_ref)
            if obj is None:
                return f"Unknown callable {op_ref!r}"
            title = op_ref
        else:
            obj = op_ref
            title = getattr(obj, "__name__", repr(obj))
        try:
            sig = str(_inspect.signature(obj))
        except (TypeError, ValueError):
            sig = "(*args, **kwargs)"
        doc = (_inspect.getdoc(obj) or "").strip()
        return f"{title}{sig}\n{doc}" if doc else f"{title}{sig}"

    def invoke_macro(self, routine_name: str, *args: Any, **kwargs: Any) -> Any:
        """Dispatch an episode-registered macro or SDK callable by string identifier."""
        sym = str(routine_name).strip()
        target = self._macro_lookup(sym) or self._wrapped_table.get(sym)
        if target is None or not callable(target):
            raise KeyError(f"unknown macro or callable {sym!r}")
        return target(*args, **kwargs)

    def compare_reference_frame(
        self,
        progress_pct: float = 50.0,
        *,
        primary_view: str = "head",
        clip_index: int = 0,
    ) -> dict[str, Any]:
        """Queue a side-by-side frame comparing live state to preview milestone ``progress_pct``."""
        ctrl = self._engine
        meta, imgs = ctrl.compare_reference_frame(
            pct=progress_pct, focus_camera=primary_view, episode_idx=clip_index
        )
        ctrl._pending_images.extend(imgs)
        return meta

    def verify_goal_visual(
        self,
        primary_view: str = "head",
        roi_box: Optional[Sequence[int]] = None,
    ) -> dict[str, Any]:
        """Queue a live-vs-reference terminal comparison plate without advancing ticks."""
        ctrl = self._engine
        meta, imgs = ctrl.verify_goal_visual(focus_camera=primary_view, crop_xyxy=roi_box)
        ctrl._pending_images.extend(imgs)
        return meta

    def magnify_view_roi(
        self,
        view: str,
        roi_box: Sequence[int],
        *,
        scale: int = 4,
        tick_spacing: int = 20,
        markers_3d: Optional[Sequence[Any]] = None,
    ) -> dict[str, Any]:
        """Render a zoomed region with pixel coordinate grid and optional projected 3D points."""
        meta, _ = self._engine.inspect_crop(
            view, roi_box, zoom=scale, grid_step=tick_spacing, world_points=markers_3d
        )
        return meta

    def draw_world_markers(
        self,
        markers_3d: Sequence[Any],
        *,
        views: Sequence[str] = ("head", "left_wrist", "right_wrist"),
        side: Optional[str] = None,
        tcp_pos_m: Optional[Any] = None,
        yaw_deg: Optional[float] = None,
        pitch_deg: float = 90.0,
        roll_deg: float = 0.0,
        jaw_span_m: float = 0.06,
    ) -> dict[str, Any]:
        """Project 3D landmarks and an optional candidate gripper frame across live cameras."""
        ctrl = self._engine
        flange = (
            ctrl.target_flange_pose(tcp_pos_m, yaw=yaw_deg, pitch=pitch_deg, roll=roll_deg, frame="grasp", arm=side)
            if tcp_pos_m is not None
            else None
        )
        meta, _ = ctrl.draw_world_markers(markers_3d, cameras=views, gripper_flange=flange, opening_m=jaw_span_m)
        return meta

    def render_pose_overlay(
        self,
        side: str,
        pos_m: Any,
        *,
        yaw_deg: Optional[float] = None,
        pitch_deg: float = 90.0,
        roll_deg: float = 0.0,
        quat_wxyz: Optional[Sequence[float]] = None,
        ref_frame: str = "grasp",
        view: str = "head",
        jaw_span_m: float = 0.06,
    ) -> dict[str, Any]:
        """Overlay a candidate gripper wireframe onto one camera image (0 ticks)."""
        ctrl = self._engine
        flange = ctrl.target_flange_pose(
            pos_m, yaw=yaw_deg, pitch=pitch_deg, roll=roll_deg,
            quaternion=quat_wxyz, frame=ref_frame, arm=side,
        )
        meta, _ = ctrl.render_pose_overlay(side, flange, camera=view, opening_m=jaw_span_m)
        return meta

    def move_to(
        self,
        side: str,
        pos_m: Any,
        *,
        yaw_deg: Optional[float] = None,
        pitch_deg: float = 90.0,
        roll_deg: float = 0.0,
        quat_wxyz: Optional[Sequence[float]] = None,
        ref_frame: str = "grasp",
        route: str = "auto",
        is_final: bool = False,
        drop_check: bool = True,
        dodge_obstacles: bool = True,
        slow: bool = False,
        permit_touch: bool = False,
        permit_yaw_flip: bool = True,
        step_len_m: Optional[float] = None,
        settle_cycles: Optional[int] = None,
        tag: str = "move_to",
    ) -> dict[str, Any]:
        """Command ``side`` to a target pose specified in ``ref_frame``."""
        ctrl = self._engine
        flange = ctrl.target_flange_pose(
            pos_m, yaw=yaw_deg, pitch=pitch_deg, roll=roll_deg,
            quaternion=quat_wxyz, frame=ref_frame, arm=side,
        )
        opts: dict[str, Any] = {}
        if step_len_m is not None:
            opts["step_m"] = float(step_len_m)
        if settle_cycles is not None:
            opts["settle_ticks"] = int(settle_cycles)
        return ctrl.motion.move_to(
            side, flange, path=route, final=is_final, guard_drop=drop_check,
            avoid_obstacles=dodge_obstacles, slow_mode=slow,
            allow_contact=permit_touch, allow_yaw_flip=permit_yaw_flip, label=tag, **opts,
        )

    def _parse_arm_spec(self, side: str, spec: Mapping[str, Any]) -> tuple[Optional[Pose], Optional[str], Optional[float], Any]:
        pose_obj: Optional[Pose] = None
        route: Optional[str] = None
        step_cap: Optional[float] = None
        target_pos = _pick_key(spec, "pos_m", "xyz")
        if target_pos is not None:
            pose_obj = self._engine.target_flange_pose(
                target_pos,
                yaw=_pick_key(spec, "yaw_deg", "yaw"),
                pitch=_pick_key(spec, "pitch_deg", "pitch", 90.0),
                roll=_pick_key(spec, "roll_deg", "roll", 0.0),
                quaternion=_pick_key(spec, "quat_wxyz", "quaternion"),
                frame=str(_pick_key(spec, "ref_frame", "frame", "grasp")),
                arm=side,
            )
            route = str(_pick_key(spec, "route", "path", "auto"))
            raw_step = _pick_key(spec, "step_len_m", "step_m")
            if raw_step is not None:
                step_cap = float(raw_step)
            elif bool(_pick_key(spec, "slow", "slow_mode", False)):
                step_cap = 0.010

        jaw_cmd: Any = _pick_key(spec, "jaw", "gripper")
        if jaw_cmd is None and spec.get("command") is not None:
            tok = str(spec["command"]).strip().lower()
            if tok in _GRIP_ALIASES:
                jaw_cmd = tok
        return pose_obj, route, step_cap, jaw_cmd

    def drive_dual_arms(
        self,
        left_cmd: Optional[Mapping[str, Any]] = None,
        right_cmd: Optional[Mapping[str, Any]] = None,
        *,
        is_final: bool = False,
        permit_touch: bool = False,
        settle_cycles: Optional[int] = None,
        tag: str = "drive_dual_arms",
    ) -> dict[str, Any]:
        """Run coordinated bimanual arm trajectories and/or synchronized gripper actions."""
        ctrl = self._engine
        goals: dict[str, Pose] = {}
        routes: dict[str, str] = {}
        steps: dict[str, float] = {}
        jaws: dict[str, Any] = {}
        contact_flag = bool(permit_touch)
        eff_ticks = settle_cycles

        for aid, cfg in (("left", left_cmd), ("right", right_cmd)):
            if cfg is None:
                continue
            p_obj, route, step_cap, jaw_cmd = self._parse_arm_spec(aid, cfg)
            if p_obj is not None and route is not None:
                goals[aid] = p_obj
                routes[aid] = route
                if step_cap is not None:
                    steps[aid] = step_cap
            if jaw_cmd is not None:
                jaws[aid] = jaw_cmd
            contact_flag = contact_flag or bool(_pick_key(cfg, "permit_touch", "allow_contact", False))
            if eff_ticks is None:
                cfg_settle = _pick_key(cfg, "settle_cycles", "settle_ticks")
                if cfg_settle is not None:
                    eff_ticks = int(cfg_settle)

        if not goals and not jaws:
            raise ValueError("drive_dual_arms() requires at least one pos_m or jaw field")

        jaw_settle = max(2, int(eff_ticks)) if eff_ticks is not None else 4
        if not goals:
            return ctrl.motion.set_grippers(jaws, settle_steps=jaw_settle, label=tag)

        extra = {"settle_ticks": int(eff_ticks)} if eff_ticks is not None else {}
        mv = ctrl.motion.move_dual_arms(
            goals, paths=routes, step_m=(steps or None), final=is_final,
            allow_contact=contact_flag, label=tag, **extra,
        )
        if not jaws or mv.get("status") not in ("tracking_reached", "contact_stopped"):
            return mv

        gr = ctrl.motion.set_grippers(jaws, settle_steps=jaw_settle, label=f"{tag}_grip")
        merged_arms = {aid: dict(info) for aid, info in mv.get("arms", {}).items()}
        for aid, info in gr["arms"].items():
            merged_arms.setdefault(aid, {}).update(info)
        return {
            **mv,
            "ticks": int(mv.get("ticks", 0)) + int(gr.get("ticks", 0)),
            "grippers": gr["arms"],
            "arms": merged_arms,
        }
