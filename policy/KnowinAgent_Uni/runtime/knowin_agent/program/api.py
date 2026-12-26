"""ProgramAPI: clean ~32-primitive namespace exposed inside sandboxed ``exec`` programs."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from knowin_agent.core.se3 import Pose
from knowin_agent.program.sdk import (
    build_contact_ops,
    build_geometry_ops,
    build_kinematics_ops,
    build_motion_ops,
    build_tracking_ops,
)
from knowin_agent.runtime.engine import RobotRuntime

DOCS_DIR = Path(__file__).resolve().parent / "docs"
DOC_TOPICS = {
    "api": "api.md",
    "manipulation": "manipulation.md",
    "playbooks": "playbooks.md",
    "recovery": "recovery.md",
}


class ProgramAPI:
    """Builds the tracked, clean callable namespace for sandboxed agent programs."""

    def __init__(self, runtime: RobotRuntime, skill_lookup: Callable[[str], Optional[Callable[..., Any]]]) -> None:
        self.rt = runtime
        self._skill_lookup = skill_lookup
        self.call_counts: dict[str, int] = {}
        self._raw_namespace: dict[str, Any] = {}
        self._wrapped_namespace: dict[str, Any] = {}
        self._build()

    def begin_program(self) -> None:
        self.call_counts.clear()
        self.rt.checkpoints.begin_program()

    def _track(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            self.call_counts[name] = self.call_counts.get(name, 0) + 1
            return fn(*args, **kwargs)

        wrapped.__name__ = name
        wrapped.__doc__ = fn.__doc__
        try:
            wrapped.__signature__ = inspect.signature(fn)
        except (TypeError, ValueError):
            pass
        return wrapped

    def api_reference(self, topic: str = "manipulation") -> str:
        """Read clean documentation for ``topic`` in ``('api', 'manipulation', 'playbooks', 'recovery')``."""
        key = str(topic).strip().lower()
        if key not in DOC_TOPICS:
            raise ValueError(f"unknown api_reference topic {topic!r}; choose from {sorted(DOC_TOPICS)}")
        return (DOCS_DIR / DOC_TOPICS[key]).read_text(encoding="utf-8")

    def describe(self, target: Any = None) -> str:
        """Print concise signature and docstring for a callable or list available primitives."""
        if target is None:
            names = sorted(k for k, v in self._wrapped_namespace.items() if callable(v))
            return f"Available callables ({len(names)}): " + ", ".join(names)
        if isinstance(target, str):
            obj = self._wrapped_namespace.get(target) or self._skill_lookup(target)
            if obj is None:
                return f"Unknown callable {target!r}"
            name = target
        else:
            obj = target
            name = getattr(obj, "__name__", repr(obj))
        try:
            sig = str(inspect.signature(obj))
        except (TypeError, ValueError):
            sig = "(*args, **kwargs)"
        doc = (inspect.getdoc(obj) or "").strip()
        return f"{name}{sig}\n{doc}" if doc else f"{name}{sig}"

    def run_skill(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Invoke a registered episode-synthesized skill OR preloaded SDK callable with arbitrary args."""
        clean = str(name).strip()
        fn = self._skill_lookup(clean)
        if fn is None:
            fn = self._wrapped_namespace.get(clean)
        if fn is None or not callable(fn):
            raise KeyError(f"unknown skill or callable {clean!r}")
        return fn(*args, **kwargs)

    def _build(self) -> None:
        rt = self.rt

        def get_observation():
            """Return the live calibrated ``Observation`` (arms, cameras, tick, detailed_instruction)."""
            return rt.obs

        def arm_status(arm: str) -> dict[str, Any]:
            """Return live flange pose, grasp XYZ, bound tool XYZ (if any), joints, and calibrated holding state for ``arm``."""
            st = rt.obs.arms[arm]
            hold = rt.motion.holding_state(arm)
            info: dict[str, Any] = {
                "arm": arm,
                "flange_pose": st.ee_pose.as_list(),
                "grasp_xyz": [round(float(v), 4) for v in rt.grasp_point(arm)],
                "joints": [round(float(v), 4) for v in st.joints],
                **hold,
            }
            tp = rt.tool_point(arm)
            if tp is not None:
                info["tool_xyz"] = [round(float(v), 4) for v in tp]
                info["tool_name"] = rt._tool_names.get(arm)
            return info

        def proprio() -> dict[str, Any]:
            """Return live proprioception snapshot for both arms plus tick and support plane height."""
            return {
                "tick": int(rt.tick),
                "obs_id": rt.obs.obs_id,
                "support_z": None if rt.support_z is None else round(float(rt.support_z), 4),
                "arms": {a: arm_status(a) for a in sorted(rt.obs.arms)},
            }

        def get_initial_origin() -> dict[str, list[float]]:
            """Return episode-start ``t=0`` flange poses ``[x, y, z, qw, qx, qy, qz]`` for both arms."""
            return {a: p.as_list() for a, p in rt.governor.origin.items()}

        def move_to(
            arm: str,
            xyz: Any,
            *,
            yaw: Optional[float] = None,
            pitch: float = 90.0,
            roll: float = 0.0,
            quaternion: Optional[Sequence[float]] = None,
            frame: str = "grasp",
            tool_point_xyz: Optional[Any] = None,
            path: str = "auto",
            final: bool = False,
            guard_drop: bool = True,
            avoid_obstacles: bool = True,
            slow_mode: bool = False,
            allow_contact: bool = False,
            allow_yaw_flip: bool = True,
            step_m: Optional[float] = None,
            settle_ticks: Optional[int] = None,
            label: str = "move_to",
        ) -> dict[str, Any]:
            """Move ``arm`` to target ``xyz`` & orientation in ``frame`` ('grasp', 'flange', 'ee', 'tip', 'tool').

            Pass ``frame='tool'`` (after ``bind_tool_point``) or ``tool_point_xyz=current_feature_xyz``
            to place a held tool tip / off-center object feature directly at ``xyz`` with zero lever-arm drift.
            Set ``slow_mode=True`` for quasi-static 1 cm Cartesian stepping; set ``allow_contact=True``
            when intentionally pressing/seating/striking.
            """
            flange = rt.target_flange_pose_with_ceiling(
                arm,
                xyz,
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                quaternion=quaternion,
                frame=frame,
                tool_point_xyz=tool_point_xyz,
            )
            extra: dict[str, Any] = {}
            if step_m is not None:
                extra["step_m"] = float(step_m)
            if settle_ticks is not None:
                extra["settle_ticks"] = int(settle_ticks)
            return rt.motion.move_to(
                arm,
                flange,
                path=path,
                final=final,
                guard_drop=guard_drop,
                avoid_obstacles=avoid_obstacles,
                slow_mode=slow_mode,
                allow_contact=allow_contact,
                allow_yaw_flip=allow_yaw_flip,
                label=label,
                **extra,
            )

        def move_path(
            arm: str,
            waypoints: Sequence[Any],
            *,
            yaw: Optional[float] = None,
            yaws: Optional[Sequence[float]] = None,
            pitch: float = 90.0,
            roll: float = 0.0,
            quaternion: Optional[Sequence[float]] = None,
            quaternions: Optional[Sequence[Sequence[float]]] = None,
            frame: str = "grasp",
            tool_point_xyz: Optional[Any] = None,
            path: str = "auto",
            guard_drop: bool = True,
            allow_contact: bool = False,
            slow_last: bool = False,
            step_m: Optional[float] = None,
            final_step_m: Optional[float] = None,
            settle_ticks: int = 4,
            label: str = "move_path",
        ) -> dict[str, Any]:
            """Execute a multi-waypoint 3D route ``waypoints`` in one continuous motion without intermediate settle stops.

            Each item in ``waypoints`` may be ``[x, y, z]`` (or a memory ref), or a dict
            ``{'xyz': ..., 'yaw': ..., 'pitch': ..., 'roll': ..., 'quaternion': ...}``.
            """
            if not waypoints:
                raise ValueError("waypoints must be non-empty")
            flanges: list[Any] = []
            q_seed = rt.obs.arms[arm].joints.copy()
            sup_z = float(rt.support_z if rt.support_z is not None else 0.765)
            for idx, wp in enumerate(waypoints):
                if isinstance(wp, Mapping):
                    pt = wp["xyz"]
                    w_yaw = wp.get("yaw", yaws[idx] if (yaws is not None and idx < len(yaws)) else yaw)
                    w_pitch = float(wp.get("pitch", pitch))
                    w_roll = float(wp.get("roll", roll))
                    w_quat = wp.get("quaternion", quaternions[idx] if (quaternions is not None and idx < len(quaternions)) else quaternion)
                else:
                    pt = wp
                    w_yaw = yaws[idx] if (yaws is not None and idx < len(yaws)) else yaw
                    w_pitch = pitch
                    w_roll = roll
                    w_quat = quaternions[idx] if (quaternions is not None and idx < len(quaternions)) else quaternion
                fl_wp = rt.target_flange_pose_with_ceiling(
                    arm,
                    pt,
                    yaw=w_yaw,
                    pitch=w_pitch,
                    roll=w_roll,
                    quaternion=w_quat,
                    frame=frame,
                    tool_point_xyz=tool_point_xyz,
                    seed=q_seed,
                )
                pt_xyz = rt.memory.resolve_xyz(pt)
                if w_quat is None and float(w_pitch) >= 75.0 and float(pt_xyz[2]) >= sup_z + 0.115:
                    q_wp, _, _ = rt.planner.solve_ik(arm, fl_wp, seed=q_seed)
                    if q_wp is not None:
                        q_seed = q_wp
                flanges.append(fl_wp)
            return rt.motion.move_sequence(
                arm,
                flanges,
                path=path,
                guard_drop=guard_drop,
                allow_contact=allow_contact,
                slow_last=slow_last,
                step_m=step_m,
                final_step_m=final_step_m,
                settle_ticks=int(settle_ticks),
                label=label,
            )

        def both(
            left_spec: Optional[Mapping[str, Any]] = None,
            right_spec: Optional[Mapping[str, Any]] = None,
            *,
            final: bool = False,
            allow_contact: bool = False,
            settle_ticks: Optional[int] = None,
            label: str = "both",
        ) -> dict[str, Any]:
            """Atomically plan, collision-check, and execute synchronized dual-arm motion and/or gripper actions.

            Each per-arm spec may provide a pose target (``xyz`` plus optional ``yaw``/``pitch``/``roll``/
            ``quaternion``/``frame``/``path``/``step_m``/``slow_mode``), a gripper target (``gripper`` in
            ``0..1`` or ``'open'``/``'close'``, or ``command`` in ``('open', 'close')``), or both (moves
            first, then actuates both grippers simultaneously in the same ticks).
            """
            targets: dict[str, Pose] = {}
            paths: dict[str, str] = {}
            steps: dict[str, float] = {}
            grip_targets: dict[str, Any] = {}
            eff_contact = bool(allow_contact)
            eff_settle = settle_ticks
            for arm, spec in (("left", left_spec), ("right", right_spec)):
                if spec is None:
                    continue
                if "xyz" in spec and spec["xyz"] is not None:
                    targets[arm] = rt.target_flange_pose_with_ceiling(
                        arm,
                        spec["xyz"],
                        yaw=spec.get("yaw"),
                        pitch=spec.get("pitch", 90.0),
                        roll=spec.get("roll", 0.0),
                        quaternion=spec.get("quaternion"),
                        frame=spec.get("frame", "grasp"),
                        tool_point_xyz=spec.get("tool_point_xyz"),
                    )
                    paths[arm] = str(spec.get("path", "auto"))
                    if spec.get("step_m") is not None:
                        steps[arm] = float(spec["step_m"])
                    elif bool(spec.get("slow_mode", False)):
                        steps[arm] = 0.010
                if "gripper" in spec and spec["gripper"] is not None:
                    grip_targets[arm] = spec["gripper"]
                elif "command" in spec and spec["command"] is not None:
                    cmd_str = str(spec["command"]).strip().lower()
                    if cmd_str in ("open", "opened", "release", "close", "closed", "grasp", "pinch"):
                        grip_targets[arm] = cmd_str
                if bool(spec.get("allow_contact", False)):
                    eff_contact = True
                if eff_settle is None and spec.get("settle_ticks") is not None:
                    eff_settle = int(spec["settle_ticks"])

            if not targets and not grip_targets:
                raise ValueError("both() requires at least one pose ('xyz') or gripper ('gripper'/'command') target")

            grip_settle = max(2, int(eff_settle)) if eff_settle is not None else 4
            if not targets:
                return rt.motion.set_grippers(grip_targets, settle_steps=grip_settle, label=label)

            extra_kw: dict[str, Any] = {}
            if eff_settle is not None:
                extra_kw["settle_ticks"] = int(eff_settle)
            move_res = rt.motion.move_both(
                targets,
                paths=paths,
                step_m=(steps or None),
                final=final,
                allow_contact=eff_contact,
                label=label,
                **extra_kw,
            )
            if not grip_targets or move_res.get("status") not in ("tracking_reached", "contact_stopped"):
                return move_res

            grip_res = rt.motion.set_grippers(grip_targets, settle_steps=grip_settle, label=f"{label}_grip")
            merged = dict(move_res)
            merged["ticks"] = int(move_res.get("ticks", 0)) + int(grip_res.get("ticks", 0))
            merged["grippers"] = grip_res["arms"]
            arms_out = {k: dict(v) for k, v in move_res.get("arms", {}).items()}
            for a, g_info in grip_res["arms"].items():
                arms_out.setdefault(a, {}).update(g_info)
            merged["arms"] = arms_out
            return merged

        def preview_plan(
            arm: str,
            xyz: Any,
            *,
            yaw: Optional[float] = None,
            pitch: float = 90.0,
            roll: float = 0.0,
            quaternion: Optional[Sequence[float]] = None,
            frame: str = "grasp",
            tool_point_xyz: Optional[Any] = None,
            camera: str = "head",
            opening_m: float = 0.06,
            show_ledger: bool = False,
        ) -> dict[str, Any]:
            """Project a planned gripper/tool pose (and optional SceneLedger 3D OBB wireframes) onto live ``camera`` RGB (0 ticks)."""
            tool_off = rt.resolve_tool_offset_flange(arm, frame=frame, tool_point_xyz=tool_point_xyz)
            flange = rt.target_flange_pose_with_ceiling(
                arm,
                xyz,
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                quaternion=quaternion,
                frame=frame,
                tool_point_xyz=tool_point_xyz,
            )
            info, _ = rt.preview_plan(
                arm, flange, camera=camera, opening_m=opening_m, tool_offset_flange=tool_off, show_ledger=show_ledger
            )
            return info

        def visualize_scene_ledger(
            cameras: Sequence[str] = ("head", "left_wrist", "right_wrist"),
            *,
            show_envelopes: bool = True,
        ) -> dict[str, Any]:
            """Render 3D SceneLedger OBB wireframes, tapered dual-jaw safety envelopes, and bound tool working points (0 ticks)."""
            info, _ = rt.visualize_scene_ledger(cameras=cameras, show_envelopes=show_envelopes)
            return info

        def zoom_view(
            camera: str,
            crop_xyxy: Sequence[int],
            *,
            zoom: int = 4,
            grid_step: int = 20,
            world_points: Optional[Sequence[Any]] = None,
            de_skew: bool = True,
        ) -> dict[str, Any]:
            """Magnify a region of ``camera`` with native [u, v] grid, optional 3D projections, and axis-aligned de-skewed previews (0 ticks)."""
            info, _ = rt.zoom_view(
                camera, crop_xyxy, zoom=zoom, grid_step=grid_step, world_points=world_points, de_skew=de_skew
            )
            return info

        def annotate_views(
            world_points: Sequence[Any],
            *,
            cameras: Sequence[str] = ("head", "left_wrist", "right_wrist"),
            arm: Optional[str] = None,
            gripper_xyz: Optional[Any] = None,
            yaw: Optional[float] = None,
            pitch: float = 90.0,
            roll: float = 0.0,
            opening_m: float = 0.06,
        ) -> dict[str, Any]:
            """Project 3D world points (and optional planned dual-fingertip pose) onto live cameras (0 ticks)."""
            flange = None
            if gripper_xyz is not None:
                flange = rt.target_flange_pose(
                    gripper_xyz, yaw=yaw, pitch=pitch, roll=roll, frame="grasp", arm=arm
                )
            info, _ = rt.annotate_views(world_points, cameras=cameras, gripper_flange=flange, opening_m=opening_m)
            return info

        def compare_with_demo_goal(focus_camera: str = "head", crop_xyxy: Optional[Sequence[int]] = None) -> dict[str, Any]:
            """Render a zero-oracle side-by-side comparison of live state vs official demo terminal goal (0 ticks)."""
            info, paths = rt.compare_with_demo_goal(focus_camera=focus_camera, crop_xyxy=crop_xyxy)
            rt._pending_images.extend(paths)
            return info

        def compare_with_demo_frame(pct: float = 50.0, *, focus_camera: str = "head", episode_idx: int = 0) -> dict[str, Any]:
            """Render a zero-oracle side-by-side comparison of live state vs official demo milestone ``pct`` (0 ticks)."""
            info, paths = rt.compare_with_demo_frame(pct=pct, focus_camera=focus_camera, episode_idx=episode_idx)
            rt._pending_images.extend(paths)
            return info

        def remember(name: str, xyz: Any, *, kind: str = "point", meta: Optional[dict] = None) -> dict[str, Any]:
            """Save a measured 3D point/pose under ``name`` for reuse within this episode."""
            return rt.memory.remember(name, xyz, kind=kind, meta=meta, tick=rt.tick, obs_id=rt.obs.obs_id).as_dict()

        def checkpoint(name: str, kind: str = "mark", **params: Any) -> dict[str, Any]:
            """Evaluate a host guard ('mark', 'native_reserve', 'pose'); aborts program on failure."""
            return rt.checkpoints.run(name, kind, **params)

        raw: dict[str, Any] = {
            # Core runtime & observation
            "get_observation": get_observation,
            "arm_status": arm_status,
            "proprio": proprio,
            "get_initial_origin": get_initial_origin,
            "move_to": move_to,
            "move_path": move_path,
            "both": both,
            "set_gripper": rt.motion.set_gripper,
            "set_grippers": rt.motion.set_grippers,
            "wait": rt.wait,
            # Perception & visual diagnostics
            "locate": rt.locate,
            "locate_all": rt.locate_all,
            "stereo_locate": rt.stereo_locate,
            "outline_landmarks": rt.outline_landmarks,
            "find_clear_surface": rt.find_clear_surface,
            "triangulate": rt.triangulate,
            "inspect_cavity": rt.inspect_cavity,
            "preview_plan": preview_plan,
            "visualize_scene_ledger": visualize_scene_ledger,
            "annotate_views": annotate_views,
            "zoom_view": zoom_view,
            "compare_with_demo_goal": compare_with_demo_goal,
            "compare_with_demo_frame": compare_with_demo_frame,
            # Memory, budget, checkpoints & introspection
            "remember": remember,
            "budget_panel": rt.governor.panel,
            "set_return_required": rt.governor.set_return_required,
            "subgoal_done": rt.governor.subgoal_done,
            "checkpoint": checkpoint,
            "scene_obstacles": rt.ledger.summary,
            "run_skill": self.run_skill,
            "describe": self.describe,
            "api_reference": self.api_reference,
        }
        raw.update(build_geometry_ops(rt))
        raw.update(build_kinematics_ops(rt))
        raw.update(build_motion_ops(rt))
        raw.update(build_contact_ops(rt))
        raw.update(build_tracking_ops(rt))

        self._raw_namespace = raw
        self._wrapped_namespace = {
            k: (self._track(k, v) if callable(v) else v) for k, v in raw.items()
        }
        # Dynamic property-like scalar convenience bound to calibrated support plane.
        self._wrapped_namespace["SUPPORT_Z"] = rt.support_z
        self._wrapped_namespace["TABLE_Z"] = rt.support_z

    def namespace(self) -> dict[str, Any]:
        self._wrapped_namespace["SUPPORT_Z"] = self.rt.support_z
        self._wrapped_namespace["TABLE_Z"] = self.rt.support_z
        return dict(self._wrapped_namespace)
