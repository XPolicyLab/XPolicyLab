"""Concurrent Pre-Execution Physical Safety & Irreversibility Gate.

Adapted from Freefall's SafetyGate for 3D robot manipulation:
1. Hard kinematic/workspace deny rules (workspace bounds, table-penetration floor,
   non-finite args, excessive single-step lift/delta).
2. <1ms kinematic fast-path for safe read-only and free-space approach/lift primitives.
3. Irreversible Release Gate (`open`):
   - Runs preliminary checks overlapped with LLM streaming, and RE-VALIDATES against
     live proprioception + support geometry at exact dispatch time!
   - If holding an object and `eef_z - support_top_z > max_release_height_m` (or
     horizontally far from the target support), DENIES `open` -> preserves grasp safely
     instead of dropping the object mid-air!
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from ..commands import Command, IRREVERSIBLE_VERBS, READONLY_VERBS
from ..decide.base import Decider
from ..types import Frame, ProprioState, SceneSnapshot


@dataclass(frozen=True)
class WorkspaceBounds:
    x_min: float = -0.65
    x_max: float = 0.65
    y_min: float = -0.65
    y_max: float = 0.65
    z_min: float = -0.05  # supports both floor (z~0.0m, LIBERO-Object) and tabletop (z~0.9m) scenes
    z_max: float = 1.55
    max_lift_m: float = 0.35
    max_delta_m: float = 0.35
    default_push_z_m: float = 0.790


@dataclass(frozen=True)
class SafetyVerdict:
    action: str  # "allow" | "deny"
    reason: str = ""
    fast: bool = False
    decision_ms: float = 0.0
    backend: str = "rules"
    recovery: str = ""  # e.g., "hold_grasp"


class SafetyGate:
    """Physical safety & irreversibility gate with overlapped assess + JIT finalize."""

    def __init__(
        self,
        decider: Decider | None = None,
        *,
        bounds: WorkspaceBounds | None = None,
        max_release_height_m: float = 0.085,
        max_release_xy_m: float = 0.14,
        enable_release_guard: bool = True,
        enable_vlm_risk: bool = False,
    ) -> None:
        self.decider = decider
        self.bounds = bounds or WorkspaceBounds()
        self.max_release_height_m = max_release_height_m
        self.max_release_xy_m = max_release_xy_m
        self.enable_release_guard = enable_release_guard
        self.enable_vlm_risk = enable_vlm_risk

    def hard_rule_check(self, cmd: Command, target_xyz: tuple[float, float, float] | None = None) -> SafetyVerdict | None:
        b = self.bounds
        v, a = cmd.verb, cmd.args
        if v == "move":
            x, y, z = a["x"], a["y"], a["z"]
            if not (b.x_min <= x <= b.x_max and b.y_min <= y <= b.y_max and b.z_min <= z <= b.z_max):
                return SafetyVerdict("deny", f"move ({x:.3f},{y:.3f},{z:.3f}) outside workspace bounds", fast=True)
        elif v == "delta":
            mag = math.sqrt(a["x"] ** 2 + a["y"] ** 2 + a["z"] ** 2)
            if mag > b.max_delta_m:
                return SafetyVerdict("deny", f"delta magnitude {mag:.3f}m > {b.max_delta_m}m", fast=True)
        elif v == "lift":
            dz = a["dz"]
            if dz < -0.25 or dz > b.max_lift_m:
                return SafetyVerdict("deny", f"lift {dz:.3f}m outside [-0.25, {b.max_lift_m}]m", fast=True)
        elif v == "skill":
            ms = int(a.get("max_steps", 0))
            if ms < 10 or ms > 180 or not str(a.get("subgoal", "")).strip():
                return SafetyVerdict("deny", f"invalid skill parameters (steps={ms})", fast=True)
        elif v == "push":
            x1, y1, x2, y2 = float(a["x1"]), float(a["y1"]), float(a["x2"]), float(a["y2"])
            z = float(a["z"]) if a.get("z") is not None else (target_xyz[2] if target_xyz is not None else b.default_push_z_m)
            sweep_len = math.hypot(x2 - x1, y2 - y1)
            if sweep_len < 0.01 or sweep_len > 0.65:
                return SafetyVerdict("deny", f"push length {sweep_len:.3f}m outside [0.01, 0.65]m", fast=True)
            for tag, px, py in (("start", x1, y1), ("mid", 0.5 * (x1 + x2), 0.5 * (y1 + y2)), ("end", x2, y2)):
                if not (b.x_min <= px <= b.x_max and b.y_min <= py <= b.y_max and b.z_min <= z <= b.z_max):
                    return SafetyVerdict("deny", f"push {tag} ({px:.3f},{py:.3f},{z:.3f}) outside workspace bounds", fast=True)
        elif v == "tilt":
            if abs(float(a["pitch_deg"])) > 135.0 or abs(float(a["roll_deg"])) > 135.0:
                return SafetyVerdict("deny", "tilt angle outside [-135, 135] deg", fast=True)
        elif v == "pour":
            deg = float(a.get("deg", 135.0))
            if deg < 45.0 or deg > 145.0:
                return SafetyVerdict("deny", f"pour angle {deg} outside [45, 145] deg", fast=True)
        elif v == "place" and a.get("ref") is None:
            x, y, z = float(a["x"]), float(a["y"]), float(a["z"])
            if not (b.x_min <= x <= b.x_max and b.y_min <= y <= b.y_max and b.z_min <= z <= b.z_max):
                return SafetyVerdict("deny", f"place ({x:.3f},{y:.3f},{z:.3f}) outside workspace bounds", fast=True)
        elif v == "servo" and a.get("ref") is None and "x" in a:
            x, y, z = float(a["x"]), float(a["y"]), float(a["z"])
            if not (b.x_min <= x <= b.x_max and b.y_min <= y <= b.y_max and b.z_min <= z <= b.z_max):
                return SafetyVerdict("deny", f"servo ({x:.3f},{y:.3f},{z:.3f}) outside workspace bounds", fast=True)
        elif v == "pick_rim" and a.get("radius_m") is not None:
            r = float(a["radius_m"])
            if r < 0.02 or r > 0.12:
                return SafetyVerdict("deny", f"pick_rim radius {r:.3f}m outside [0.02, 0.12]m", fast=True)
        elif v == "pick_side" and a.get("pitch_deg") is not None:
            p = float(a["pitch_deg"])
            if p < 35.0 or p > 95.0:
                return SafetyVerdict("deny", f"pick_side pitch {p:.1f}deg outside [35, 95]deg", fast=True)
        if target_xyz is not None:
            tx, ty, tz = target_xyz
            if not (b.x_min <= tx <= b.x_max and b.y_min <= ty <= b.y_max and b.z_min <= tz <= b.z_max):
                return SafetyVerdict("deny", f"resolved target ({tx:.3f},{ty:.3f},{tz:.3f}) outside workspace", fast=True)
        return None

    async def assess_preliminary(
        self,
        cmd: Command,
        *,
        task: str,
        frame: Frame | None,
        scene: SceneSnapshot,
        proprio: ProprioState | None,
        epoch: int,
    ) -> SafetyVerdict:
        """Runs concurrently at stream-line arrival to overlap risk latency with generation."""
        t0 = time.perf_counter()
        hard = self.hard_rule_check(cmd)
        if hard is not None:
            return hard
        if cmd.verb in READONLY_VERBS:
            return SafetyVerdict("allow", "readonly fast-path", fast=True, backend="fast_path")
        if cmd.verb not in IRREVERSIBLE_VERBS:
            return SafetyVerdict("allow", "kinematic fast-path", fast=True, backend="fast_path")
        # Irreversible verb (`open`): optional overlapped VLM risk check
        if self.enable_vlm_risk and self.decider is not None and frame is not None:
            res = await self.decider.risk(
                task=task,
                command_raw=cmd.raw,
                frame=frame,
                scene=scene,
                proprio=proprio,
                epoch=epoch,
            )
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if res.verdict in ("HOLD", "REJECT"):
                return SafetyVerdict(
                    "deny",
                    f"vlm_risk {res.verdict}: {res.reason}",
                    fast=False,
                    decision_ms=ms,
                    backend=res.backend,
                    recovery="hold_grasp",
                )
            return SafetyVerdict("allow", f"vlm_risk PASS: {res.reason}", fast=False, decision_ms=ms, backend=res.backend)
        return SafetyVerdict("allow", "pending JIT release check", fast=True, backend="jit_deferred")

    def finalize_jit(
        self,
        cmd: Command,
        prelim: SafetyVerdict,
        *,
        target_xyz: tuple[float, float, float] | None,
        live_proprio: ProprioState | None,
        live_scene: SceneSnapshot,
        held_ref: str | None,
    ) -> SafetyVerdict:
        """Re-validate against live physical state right before controller handoff."""
        if prelim.action == "deny":
            return prelim
        hard = self.hard_rule_check(cmd, target_xyz=target_xyz)
        if hard is not None:
            return hard
        if cmd.verb == "open" and self.enable_release_guard:
            holding = (held_ref is not None) or (live_proprio is not None and live_proprio.holding_object)
            if holding and live_proprio is not None:
                ex, ey, ez = live_proprio.eef_pos
                # Check explicit support target if provided, else check nearest non-held scene element or table
                sup_el = None
                ref = cmd.args.get("ref")
                if ref:
                    cand = live_scene.get(ref) or live_scene.by_obj_id(cmd.args["obj_id"])
                    if cand is not None and cand.ref != held_ref:
                        sup_el = cand
                if sup_el is not None:
                    sx, sy = sup_el.center_xyz[0], sup_el.center_xyz[1]
                    xy_err = math.hypot(ex - sx, ey - sy)
                    z_above = ez - sup_el.z_top
                    if z_above > self.max_release_height_m:
                        return SafetyVerdict(
                            "deny",
                            f"open denied: gripper is {z_above*100:.1f}cm above {sup_el.ref} support "
                            f"(max {self.max_release_height_m*100:.1f}cm); descend with 'reach {sup_el.ref} support slow' first",
                            fast=True,
                            backend="release_floor",
                            recovery="hold_grasp",
                        )
                    if xy_err > self.max_release_xy_m:
                        return SafetyVerdict(
                            "deny",
                            f"open denied: gripper is {xy_err*100:.1f}cm laterally off {sup_el.ref}; align over support first",
                            fast=True,
                            backend="release_floor",
                            recovery="hold_grasp",
                        )
                else:
                    # No valid support ref (e.g. model wrote `open o1:1` naming the held object itself!)
                    # Infer nominal support floor dynamically from observed scene elements (handles z~0 and z~0.9 scenes)
                    z_floor = min((el.z_min for el in live_scene.elements.values()), default=0.0)
                    min_z_clearance = ez - z_floor
                    nearest_name = "table"
                    for el in live_scene.elements.values():
                        if el.ref == held_ref or el.attached:
                            continue
                        if math.hypot(ex - el.center_xyz[0], ey - el.center_xyz[1]) <= self.max_release_xy_m:
                            clr = ez - el.z_top
                            if clr < min_z_clearance:
                                min_z_clearance = clr
                                nearest_name = el.ref
                    if min_z_clearance > self.max_release_height_m:
                        return SafetyVerdict(
                            "deny",
                            f"open denied: gripper is {min_z_clearance*100:.1f}cm above {nearest_name} "
                            f"(holding {held_ref or 'object'}); descend to support height before opening",
                            fast=True,
                            backend="release_floor",
                            recovery="hold_grasp",
                        )
        return prelim

    def check_vla_action(
        self,
        action: list[float],
        eef_pos: tuple[float, float, float] | None,
    ) -> tuple[bool, str]:
        """Per-step finite-action and workspace-envelope safety check for closed-loop VLA skills."""
        if len(action) != 7 or not all(math.isfinite(float(x)) for x in action):
            return False, "non-finite VLA action"
        if eef_pos is not None:
            b = self.bounds
            ex, ey, ez = eef_pos
            if not (b.x_min <= ex <= b.x_max and b.y_min <= ey <= b.y_max and b.z_min <= ez <= b.z_max):
                return False, f"VLA EEF ({ex:.3f},{ey:.3f},{ez:.3f}) outside workspace bounds"
        return True, ""
