"""v6.5 zero-training parameterized atomic skill library.

Every skill is a strongly typed tool with four contracts:
    preconditions(ctx, params)  -> may the skill run in the current state? (else reason + suggested skill)
    parameters                  -> pydantic schema of geometric parameters (defaults derived from O_grasp)
    termination(params)         -> conditions the fast loop enforces (duration, contact, arrival checks)
    postconditions(params)      -> physical outcome the slow-loop VerifyEffect node must observe

Legacy v6.0 names (top_grasp / side_grasp / tilted_grasp / pinch_grasp / push_align / place_controlled) are
aliases of the unified `grasp` / `push` / `place` skills and produce the same nominal trajectories.

Coordinate convention (matching HarnessBase URDF):
- TCP -Z points along gripper approach direction (downward at R = I).
- TCP  Y is the finger closing axis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Type

import numpy as np
from pydantic import BaseModel, Field

from tvwla.math_utils.lie import exp_so3
from tvwla.schemas.ipc import SE3Waypoint, SkillCommand
from tvwla.schemas.state import CANONICAL_SKILLS, LEGACY_SKILL_ALIASES
from tvwla.schemas.state_core import GraspObjectState

GraspMode = Literal["top", "side", "tilted", "pinch"]
FULL_MASK = np.ones(8, dtype=np.float32)
POS_ONLY_MASK = np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=np.float32)
POS_GRIP_MASK = np.array([1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32)


def _rot_z(yaw: float) -> np.ndarray:
    return exp_so3(np.array([0.0, 0.0, yaw], dtype=np.float64))


def _rot_y(pitch: float) -> np.ndarray:
    return exp_so3(np.array([0.0, pitch, 0.0], dtype=np.float64))


def _rot_x(roll: float) -> np.ndarray:
    return exp_so3(np.array([roll, 0.0, 0.0], dtype=np.float64))


def _v3(x: Any, default: Optional[np.ndarray] = None) -> np.ndarray:
    if x is None:
        if default is None:
            raise ValueError("missing 3D vector parameter")
        return np.asarray(default, dtype=np.float64).copy()
    return np.asarray(x, dtype=np.float64).reshape(3).copy()


# ============================================================================ context & contracts
@dataclass
class SkillContext:
    """Snapshot of everything a skill may condition on (no pixels: geometry + memory only)."""

    p_cur: np.ndarray
    R_cur: np.ndarray
    o_grasp: Optional[GraspObjectState] = None
    holding: bool = False
    held_object_id: Optional[str] = None
    object_id: Optional[str] = None
    arm: str = "auto"
    bimanual: bool = False
    other_arm_free: bool = True
    home_p: Optional[np.ndarray] = None
    home_R: Optional[np.ndarray] = None
    held_object_pos: Optional[np.ndarray] = None
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreconditionResult:
    ok: bool
    reason: str = ""
    suggest: Optional[str] = None


OK = PreconditionResult(True)


# ============================================================================ parameter schemas
class GraspParams(BaseModel):
    mode: GraspMode = "top"
    p_obj: List[float] = Field(default_factory=lambda: [0.42, 0.0, 0.03], min_length=3, max_length=3)
    yaw: float = 0.0
    pitch: float = 0.85  # side grasp tilt (rad from vertical)
    tilt_deg: float = 71.0  # tilted grasp angle from horizontal table
    grip_width: float = 0.5
    f_nom: float = 0.48
    offset: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    approach_height: float = 0.13
    lift_height: float = 0.14


class PlaceParams(BaseModel):
    p_dst: List[float] = Field(default_factory=lambda: [0.42, 0.14, 0.04], min_length=3, max_length=3)
    yaw: float = 0.0
    f_release: float = 0.1
    above_height: float = 0.13


class ReleaseParams(BaseModel):
    open_width: float = 1.0
    retreat_dz: float = 0.06


class PushParams(BaseModel):
    p_start: Optional[List[float]] = None
    p_end: Optional[List[float]] = None
    push_force: float = 0.32
    preparatory: bool = False


class MoveHeldParams(BaseModel):
    """pull / slide: drag a held object along the support surface."""

    p_end: List[float] = Field(..., min_length=3, max_length=3)
    keep_contact: bool = True
    f_nom: float = 0.5


class AlignParams(BaseModel):
    p_target: List[float] = Field(..., min_length=3, max_length=3)
    yaw_target: float = 0.0
    hover_dz: float = 0.03
    tolerance_m: float = 0.004


class InsertParams(BaseModel):
    p_hole: List[float] = Field(..., min_length=3, max_length=3)
    depth_m: float = 0.03
    hover_dz: float = 0.03
    max_misalign_m: float = 0.006
    f_insert: float = 0.45
    yaw: float = 0.0


class RotateParams(BaseModel):
    angle_rad: float = math.pi / 2
    axis: Literal["x", "y", "z"] = "z"


class PressParams(BaseModel):
    p_press: List[float] = Field(..., min_length=3, max_length=3)
    depth_m: float = 0.01
    press_force: float = 0.5


class TiltParams(BaseModel):
    angle_rad: float = 0.6
    axis: Literal["x", "y"] = "x"


class PourParams(BaseModel):
    p_container: List[float] = Field(..., min_length=3, max_length=3)
    pour_height: float = 0.12
    tilt_rad: float = 1.6
    hold_s: float = 0.6


class HoldParams(BaseModel):
    duration_s: float = 0.5


class HandoverParams(BaseModel):
    p_meet: List[float] = Field(default_factory=lambda: [0.40, 0.0, 0.30], min_length=3, max_length=3)
    giver: Literal["left", "right"] = "right"
    receiver: Literal["left", "right"] = "left"


class SupportParams(BaseModel):
    p_support: List[float] = Field(..., min_length=3, max_length=3)
    f_support: float = 0.3


class InspectParams(BaseModel):
    p_view: Optional[List[float]] = None
    view_height: float = 0.16
    dwell_s: float = 0.25


class EmptyParams(BaseModel):
    pass


class RegraspParams(GraspParams):
    release_first: bool = True


class RetractParams(BaseModel):
    lift_dz: float = 0.12


# ============================================================================ skill base
class AtomicSkill:
    name: str = ""
    category: str = ""
    param_model: Type[BaseModel] = EmptyParams
    preparatory: bool = False
    uses_ppo: bool = False
    action_mask: np.ndarray = FULL_MASK
    requires_holding: Optional[bool] = None  # True: must hold, False: must be free, None: either
    requires_bimanual: bool = False
    perception_only: bool = False

    # ---- contracts
    def preconditions(self, ctx: SkillContext, params: Dict[str, Any]) -> PreconditionResult:
        if self.requires_bimanual and not ctx.bimanual:
            return PreconditionResult(False, f"'{self.name}' requires a bimanual embodiment")
        if self.requires_holding is True and not ctx.holding:
            return PreconditionResult(False, f"'{self.name}' requires a held object", suggest="grasp")
        if self.requires_holding is False and ctx.holding:
            return PreconditionResult(False, f"'{self.name}' requires a free gripper", suggest="place")
        try:
            self.parse(params)
        except Exception as exc:
            return PreconditionResult(False, f"invalid parameters for '{self.name}': {exc}")
        return OK

    def default_params(self, o: Optional[GraspObjectState], ctx: SkillContext) -> Dict[str, Any]:
        return {}

    def termination(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {"max_duration_s": 8.0}

    def postconditions(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {"type": "none"}

    def variants(self, o: Optional[GraspObjectState], ctx: SkillContext, base: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Alternative parameterizations RSI may try after a failure of the base parameters."""
        return []

    def generate(self, ctx: SkillContext, params: Dict[str, Any]) -> List[SE3Waypoint]:
        raise NotImplementedError

    # ---- helpers
    def parse(self, params: Dict[str, Any]) -> BaseModel:
        known = {k: v for k, v in params.items() if k in self.param_model.model_fields}
        return self.param_model.model_validate(known)


# ============================================================================ grasp family
class GraspSkill(AtomicSkill):
    name = "grasp"
    category = "grasp"
    param_model = GraspParams
    uses_ppo = True
    requires_holding = False

    def default_params(self, o: Optional[GraspObjectState], ctx: SkillContext, mode: str = "top", tilted_deg: float = 71.0) -> Dict[str, Any]:
        assert o is not None
        width_norm = max(0.12, min(0.68, (o.dims[1] * 0.72) / 0.095))
        f_nom = float(max(0.35, min(0.68, 0.35 + 0.35 * o.weight_level + 0.15 * (1.0 - o.friction_prior))))
        params: Dict[str, Any] = {"mode": mode, "p_obj": list(o.p_obj), "yaw": o.yaw_rad(), "grip_width": width_norm, "f_nom": f_nom}
        if mode == "side":
            params["pitch"] = 0.85
        elif mode == "tilted":
            params["tilt_deg"] = float(tilted_deg)
        elif mode == "pinch":
            params["grip_width"] = 0.14
            params["f_nom"] = max(f_nom, 0.48)
        return params

    def variants(self, o: Optional[GraspObjectState], ctx: SkillContext, base: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Same mode, different grasp point / depth / jaw orientation (RSI parameter-level retry)."""
        if o is None:
            return []
        ax = np.asarray(o.main_axis, dtype=np.float64)
        along = 0.25 * float(o.dims[0])
        out: List[Dict[str, Any]] = []
        lower = dict(base)
        lower["offset"] = [0.0, 0.0, -min(0.008, 0.25 * float(o.dims[2]))]
        out.append(lower)
        if base.get("mode", "top") in ("top", "pinch"):
            rot = dict(base)
            rot["yaw"] = float(base.get("yaw", 0.0)) + math.pi / 2
            out.append(rot)
        for sgn in (1.0, -1.0):
            shifted = dict(base)
            shifted["offset"] = [float(sgn * along * ax[0]), float(sgn * along * ax[1]), 0.0]
            out.append(shifted)
        return out

    def termination(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {"max_duration_s": 8.0, "contact_check_phase": "lift", "arrival_checks": ["pregrasp", "grasp"], "verify_lift": True}

    def postconditions(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {"type": "grasp_lift", "lift_height": float(params.get("lift_height", 0.14))}

    def generate(self, ctx: SkillContext, params: Dict[str, Any], segment: str = "full") -> List[SE3Waypoint]:
        g = self.parse(params)
        p_obj = np.asarray(g.p_obj, dtype=np.float64) + np.asarray(g.offset, dtype=np.float64)
        if g.mode == "top":
            wps = self._top(ctx.p_cur, ctx.R_cur, p_obj, g.yaw, g.grip_width, g.f_nom, g.approach_height, g.lift_height)
        elif g.mode == "side":
            wps = self._side(ctx.p_cur, ctx.R_cur, p_obj, g.yaw, g.pitch, g.grip_width, g.f_nom)
        elif g.mode == "tilted":
            wps = self._tilted(ctx.p_cur, ctx.R_cur, p_obj, g.yaw, g.tilt_deg, g.grip_width, g.f_nom)
        else:
            wps = self._pinch(ctx.p_cur, ctx.R_cur, p_obj, g.yaw, g.grip_width, g.f_nom)
        return split_segment(wps, segment)

    # Trajectories identical to v6.0 (validated in the 6/7-DoF zero-training tests) + arrival checks
    @staticmethod
    def _top(p_cur, R_cur, p_obj, yaw, grip_width, f_nom, approach_h=0.13, lift_h=0.14) -> List[SE3Waypoint]:
        R_grasp = _rot_z(yaw)
        p_pre = p_obj + np.array([0.0, 0.0, approach_h])
        p_lift = p_obj + np.array([0.0, 0.0, lift_h])
        return [
            SE3Waypoint(0.00, p_cur.copy(), R_cur.copy(), 1.0, 0.15, "approach", False),
            SE3Waypoint(0.45, p_pre, R_grasp, 1.0, 0.15, "pregrasp", False, check_arrival=True),
            SE3Waypoint(0.85, p_obj.copy(), R_grasp, 1.0, 0.20, "grasp", False, check_arrival=True),
            SE3Waypoint(1.15, p_obj.copy(), R_grasp, grip_width, f_nom, "grasp", True),
            SE3Waypoint(1.70, p_lift, R_grasp, grip_width, f_nom, "lift", True),
        ]

    @staticmethod
    def _side(p_cur, R_cur, p_obj, yaw, pitch, grip_width, f_nom) -> List[SE3Waypoint]:
        tilt_rad = float(np.clip(pitch, 0.65, 1.05))
        R_grasp = _rot_z(yaw) @ _rot_y(-tilt_rad)
        approach_axis = -R_grasp[:, 2]
        p_pre = p_obj - 0.11 * approach_axis
        p_pre[2] = max(p_pre[2], p_obj[2] + 0.04)
        p_lift = p_obj + np.array([0.0, 0.0, 0.12])
        return [
            SE3Waypoint(0.00, p_cur.copy(), R_cur.copy(), 1.0, 0.15, "approach", False),
            SE3Waypoint(0.50, p_pre, R_grasp, 1.0, 0.15, "pregrasp", False, check_arrival=True),
            SE3Waypoint(0.90, p_obj.copy(), R_grasp, 1.0, 0.25, "grasp", False, check_arrival=True),
            SE3Waypoint(1.22, p_obj.copy(), R_grasp, grip_width, f_nom, "grasp", True),
            SE3Waypoint(1.78, p_lift, R_grasp, grip_width, f_nom, "lift", True),
        ]

    @staticmethod
    def _tilted(p_cur, R_cur, p_obj, yaw, tilt_deg, grip_width, f_nom) -> List[SE3Waypoint]:
        from_vert_rad = math.radians(max(5.0, min(60.0, 90.0 - tilt_deg)))
        R_grasp = _rot_z(yaw) @ _rot_y(-from_vert_rad)
        approach_axis = -R_grasp[:, 2]
        p_pre = p_obj - 0.12 * approach_axis
        p_pre[2] = max(p_pre[2], 0.14)
        p_lift = p_obj + np.array([0.0, 0.0, 0.14])
        return [
            SE3Waypoint(0.00, p_cur.copy(), R_cur.copy(), 1.0, 0.15, "approach", False),
            SE3Waypoint(0.45, p_pre, R_grasp, 1.0, 0.15, "pregrasp", False, check_arrival=True),
            SE3Waypoint(0.85, p_obj.copy(), R_grasp, 1.0, 0.22, "grasp", False, check_arrival=True),
            SE3Waypoint(1.18, p_obj.copy(), R_grasp, grip_width, f_nom, "grasp", True),
            SE3Waypoint(1.75, p_lift, R_grasp, grip_width, f_nom, "lift", True),
        ]

    @staticmethod
    def _pinch(p_cur, R_cur, p_obj, yaw, grip_width, f_nom) -> List[SE3Waypoint]:
        R_grasp = _rot_z(yaw)
        pinch_w = float(np.clip(grip_width, 0.08, 0.24))
        p_pre = p_obj + np.array([0.0, 0.0, 0.11])
        p_target = p_obj.copy()
        p_target[2] = max(p_obj[2], 0.010)
        p_lift = p_target + np.array([0.0, 0.0, 0.13])
        return [
            SE3Waypoint(0.00, p_cur.copy(), R_cur.copy(), 0.7, 0.15, "approach", False),
            SE3Waypoint(0.42, p_pre, R_grasp, 0.6, 0.15, "pregrasp", False, check_arrival=True),
            SE3Waypoint(0.82, p_target, R_grasp, 0.45, 0.20, "grasp", False, check_arrival=True),
            SE3Waypoint(1.14, p_target, R_grasp, pinch_w, f_nom, "grasp", True),
            SE3Waypoint(1.68, p_lift, R_grasp, pinch_w, f_nom, "lift", True),
        ]


class RegraspSkill(GraspSkill):
    """Open in place, back off, then grasp again with adjusted parameters (recovery)."""

    name = "regrasp"
    category = "recovery"
    param_model = RegraspParams
    requires_holding = None

    def generate(self, ctx: SkillContext, params: Dict[str, Any], segment: str = "full") -> List[SE3Waypoint]:
        g = self.parse(params)
        wps: List[SE3Waypoint] = []
        p0 = ctx.p_cur.copy()
        if getattr(g, "release_first", True):
            p_up = p0 + np.array([0.0, 0.0, 0.05])
            wps = [
                SE3Waypoint(0.00, p0, ctx.R_cur.copy(), 0.4, 0.2, "release", False),
                SE3Waypoint(0.25, p0, ctx.R_cur.copy(), 1.0, 0.1, "release", False),
                SE3Waypoint(0.55, p_up, ctx.R_cur.copy(), 1.0, 0.1, "retract", False),
            ]
            ctx2 = SkillContext(p_cur=p_up, R_cur=ctx.R_cur, o_grasp=ctx.o_grasp)
            tail = GraspSkill.generate(self, ctx2, params)
            t0 = 0.55
            wps += [
                SE3Waypoint(t0 + w.t_sec, w.position, w.rotation, w.grip_width, w.nominal_force, w.phase, w.check_contact, w.check_arrival)
                for w in tail[1:]
            ]
            return split_segment(wps, segment)
        return GraspSkill.generate(self, ctx, params, segment)


# ============================================================================ placement
class PlaceSkill(AtomicSkill):
    name = "place"
    category = "place"
    param_model = PlaceParams
    requires_holding = True

    def default_params(self, o: Optional[GraspObjectState], ctx: SkillContext) -> Dict[str, Any]:
        dst = ctx.extras.get("place_target") or [0.42, 0.14, max((o.p_obj[2] if o else 0.03), 0.03)]
        return {"p_dst": list(dst), "yaw": o.yaw_rad() if o else 0.0, "f_release": 0.1}

    def variants(self, o, ctx, base):
        hi = dict(base)
        hi["p_dst"] = [base["p_dst"][0], base["p_dst"][1], float(base["p_dst"][2]) + 0.01]
        return [hi]

    def postconditions(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {"type": "placed_in_region", "p_dst": list(params.get("p_dst", [0, 0, 0]))}

    def generate(self, ctx: SkillContext, params: Dict[str, Any]) -> List[SE3Waypoint]:
        g = self.parse(params)
        p_dst = np.asarray(g.p_dst, dtype=np.float64)
        R_place = _rot_z(g.yaw)
        p_above = p_dst + np.array([0.0, 0.0, g.above_height])
        p_touch = p_dst.copy()
        p_touch[2] = max(p_touch[2], 0.025)
        return [
            SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 0.40, 0.45, "move", False),
            SE3Waypoint(0.55, p_above, R_place, 0.40, 0.45, "move", False, check_arrival=True),
            SE3Waypoint(1.00, p_touch, R_place, 0.40, 0.25, "release", False),
            SE3Waypoint(1.25, p_touch, R_place, 1.00, g.f_release, "release", False),
            SE3Waypoint(1.65, p_above, R_place, 1.00, 0.10, "retract", False),
        ]


class ReleaseSkill(AtomicSkill):
    name = "release"
    category = "place"
    param_model = ReleaseParams
    requires_holding = True

    def postconditions(self, params):
        return {"type": "released"}

    def generate(self, ctx, params):
        g = self.parse(params)
        p_up = ctx.p_cur + np.array([0.0, 0.0, g.retreat_dz])
        return [
            SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 0.4, 0.2, "release", False),
            SE3Waypoint(0.30, ctx.p_cur.copy(), ctx.R_cur.copy(), g.open_width, 0.1, "release", False),
            SE3Waypoint(0.65, p_up, ctx.R_cur.copy(), g.open_width, 0.1, "retract", False),
        ]


# ============================================================================ planar motion
class PushSkill(AtomicSkill):
    name = "push"
    category = "move"
    param_model = PushParams
    requires_holding = False
    uses_ppo = False

    def default_params(self, o, ctx):
        assert o is not None
        p = list(o.p_obj)
        return {
            "p_start": [p[0] - 0.07, p[1], max(p[2], 0.02)],
            "p_end": [p[0] + 0.03, p[1], max(p[2], 0.02)],
            "push_force": 0.32,
        }

    def postconditions(self, params):
        ps, pe = _v3(params.get("p_start"), np.zeros(3)), _v3(params.get("p_end"), np.zeros(3))
        return {
            "type": "displaced",
            "direction": (pe - ps).tolist(),
            "expected_m": float(np.linalg.norm(pe - ps)) * 0.4,
            "p_end": pe.tolist(),
            "preparatory": bool(params.get("preparatory", False)),
        }

    def generate(self, ctx, params):
        g = self.parse(params)
        p_obj = np.asarray(ctx.o_grasp.p_obj if ctx.o_grasp else [0.42, 0.0, 0.03], dtype=np.float64)
        p_start = _v3(g.p_start, p_obj - np.array([0.07, 0.0, 0.0]))
        p_end = _v3(g.p_end, p_obj + np.array([0.04, 0.0, 0.0]))
        R_push = np.eye(3, dtype=np.float64)
        p_above_start = p_start + np.array([0.0, 0.0, 0.10])
        p_s = p_start.copy()
        p_s[2] = max(p_s[2], 0.020)
        p_e = p_end.copy()
        p_e[2] = max(p_e[2], 0.020)
        p_above_end = p_e + np.array([0.0, 0.0, 0.12])
        return [
            SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 0.10, 0.20, "approach", False),
            SE3Waypoint(0.40, p_above_start, R_push, 0.10, 0.20, "pregrasp", False),
            SE3Waypoint(0.70, p_s, R_push, 0.10, g.push_force, "push", False),
            SE3Waypoint(1.20, p_e, R_push, 0.10, g.push_force, "push", False),
            SE3Waypoint(1.55, p_above_end, R_push, 0.80, 0.15, "retract", False),
        ]


class PullSkill(AtomicSkill):
    name = "pull"
    category = "move"
    param_model = MoveHeldParams
    requires_holding = True
    uses_ppo = True

    def default_params(self, o, ctx):
        dst = ctx.extras.get("place_target") or (list(o.p_obj) if o is not None else None)
        return {"p_end": list(dst)} if dst is not None else {}

    def postconditions(self, params):
        return {"type": "held_displaced", "p_end": list(params["p_end"])}

    def generate(self, ctx, params):
        g = self.parse(params)
        p_end = np.asarray(g.p_end, dtype=np.float64)
        if not g.keep_contact:
            p_end = p_end + np.array([0.0, 0.0, 0.01])
        return [
            SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 0.35, g.f_nom, "move", True),
            SE3Waypoint(0.90, p_end, ctx.R_cur.copy(), 0.35, g.f_nom, "move", True),
        ]


class SlideSkill(PullSkill):
    name = "slide"


# ============================================================================ fine manipulation
class AlignSkill(AtomicSkill):
    name = "align"
    category = "fine"
    param_model = AlignParams
    requires_holding = True
    uses_ppo = True

    def default_params(self, o, ctx):
        dst = ctx.extras.get("place_target") or (list(o.p_obj) if o is not None else None)
        return {"p_target": list(dst)} if dst is not None else {}

    def postconditions(self, params):
        return {"type": "aligned", "p_target": list(params["p_target"]), "tol": float(params.get("tolerance_m", 0.004))}

    def generate(self, ctx, params):
        g = self.parse(params)
        p_hover = np.asarray(g.p_target, dtype=np.float64) + np.array([0.0, 0.0, g.hover_dz])
        R = _rot_z(g.yaw_target)
        return [
            SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 0.35, 0.45, "move", True),
            SE3Waypoint(0.70, p_hover, R, 0.35, 0.45, "move", True, check_arrival=True),
            SE3Waypoint(1.00, p_hover, R, 0.35, 0.45, "move", True),
        ]


class InsertSkill(AtomicSkill):
    name = "insert"
    category = "fine"
    param_model = InsertParams
    requires_holding = True
    uses_ppo = True

    def default_params(self, o, ctx):
        dst = ctx.extras.get("place_target") or (list(o.p_obj) if o is not None else None)
        return {"p_hole": list(dst)} if dst is not None else {}

    def preconditions(self, ctx, params):
        base = super().preconditions(ctx, params)
        if not base.ok:
            return base
        g = self.parse(params)
        ref = ctx.held_object_pos if ctx.held_object_pos is not None else ctx.p_cur
        misalign = float(np.linalg.norm(np.asarray(ref[:2]) - np.asarray(g.p_hole[:2])))
        if misalign > g.max_misalign_m:
            return PreconditionResult(False, f"insert misalignment {misalign * 1000:.1f} mm > {g.max_misalign_m * 1000:.1f} mm", suggest="align")
        return OK

    def postconditions(self, params):
        return {"type": "inserted", "p_hole": list(params["p_hole"]), "depth_m": float(params.get("depth_m", 0.03))}

    def generate(self, ctx, params):
        g = self.parse(params)
        hole = np.asarray(g.p_hole, dtype=np.float64)
        R = _rot_z(g.yaw)
        p_hover = hole + np.array([0.0, 0.0, g.hover_dz])
        p_in = hole - np.array([0.0, 0.0, g.depth_m])
        return [
            SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 0.35, 0.45, "move", True),
            SE3Waypoint(0.40, p_hover, R, 0.35, 0.45, "move", True, check_arrival=True),
            SE3Waypoint(1.10, p_in, R, 0.35, g.f_insert, "grasp", True),
            SE3Waypoint(1.40, p_in, R, 1.00, 0.10, "release", False),
            SE3Waypoint(1.80, p_hover + np.array([0.0, 0.0, 0.05]), R, 1.00, 0.10, "retract", False),
        ]


class RotateSkill(AtomicSkill):
    name = "rotate"
    category = "fine"
    param_model = RotateParams
    requires_holding = True
    uses_ppo = True

    def postconditions(self, params):
        return {"type": "rotated", "angle_rad": float(params.get("angle_rad", 0.0)), "axis": params.get("axis", "z")}

    def generate(self, ctx, params):
        g = self.parse(params)
        dR = {"x": _rot_x, "y": _rot_y, "z": _rot_z}[g.axis](g.angle_rad)
        R_end = ctx.R_cur @ dR
        n = max(2, int(abs(g.angle_rad) / 0.5) + 1)
        wps = [SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 0.35, 0.5, "move", True)]
        for k in range(1, n + 1):
            Rk = ctx.R_cur @ {"x": _rot_x, "y": _rot_y, "z": _rot_z}[g.axis](g.angle_rad * k / n)
            wps.append(SE3Waypoint(0.35 * k, ctx.p_cur.copy(), Rk, 0.35, 0.5, "move", True))
        wps[-1] = SE3Waypoint(wps[-1].t_sec, ctx.p_cur.copy(), R_end, 0.35, 0.5, "move", True)
        return wps


class PressSkill(AtomicSkill):
    name = "press"
    category = "fine"
    param_model = PressParams
    uses_ppo = False

    def default_params(self, o, ctx):
        return {"p_press": list(o.p_obj)} if o is not None else {}

    def postconditions(self, params):
        return {"type": "pressed", "p_press": list(params["p_press"])}

    def generate(self, ctx, params):
        g = self.parse(params)
        p = np.asarray(g.p_press, dtype=np.float64)
        R = np.eye(3)
        return [
            SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 0.10, 0.2, "approach", False),
            SE3Waypoint(0.45, p + np.array([0.0, 0.0, 0.06]), R, 0.10, 0.2, "pregrasp", False, check_arrival=True),
            SE3Waypoint(0.80, p - np.array([0.0, 0.0, g.depth_m]), R, 0.10, g.press_force, "push", False),
            SE3Waypoint(1.05, p - np.array([0.0, 0.0, g.depth_m]), R, 0.10, g.press_force, "push", False),
            SE3Waypoint(1.40, p + np.array([0.0, 0.0, 0.08]), R, 0.10, 0.15, "retract", False),
        ]


# ============================================================================ pose manipulation
class TiltSkill(AtomicSkill):
    name = "tilt"
    category = "pose"
    param_model = TiltParams
    requires_holding = True
    uses_ppo = True

    def postconditions(self, params):
        return {"type": "rotated", "angle_rad": float(params.get("angle_rad", 0.0)), "axis": params.get("axis", "x")}

    def generate(self, ctx, params):
        g = self.parse(params)
        R_end = ctx.R_cur @ (_rot_x(g.angle_rad) if g.axis == "x" else _rot_y(g.angle_rad))
        return [
            SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 0.35, 0.5, "move", True),
            SE3Waypoint(0.80, ctx.p_cur.copy(), R_end, 0.35, 0.5, "move", True),
        ]


class PourSkill(AtomicSkill):
    name = "pour"
    category = "pose"
    param_model = PourParams
    requires_holding = True
    uses_ppo = True

    def default_params(self, o, ctx):
        dst = ctx.extras.get("place_target") or (list(o.p_obj) if o is not None else None)
        return {"p_container": list(dst)} if dst is not None else {}

    def postconditions(self, params):
        return {"type": "poured", "p_container": list(params["p_container"]), "tilt_rad": float(params.get("tilt_rad", 1.6))}

    def generate(self, ctx, params):
        g = self.parse(params)
        p_above = np.asarray(g.p_container, dtype=np.float64) + np.array([0.0, 0.0, g.pour_height])
        R_pour = ctx.R_cur @ _rot_x(g.tilt_rad)
        return [
            SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 0.35, 0.5, "move", True),
            SE3Waypoint(0.70, p_above, ctx.R_cur.copy(), 0.35, 0.5, "move", True, check_arrival=True),
            SE3Waypoint(1.30, p_above, R_pour, 0.35, 0.5, "move", True),
            SE3Waypoint(1.30 + g.hold_s, p_above, R_pour, 0.35, 0.5, "move", True),
            SE3Waypoint(1.90 + g.hold_s, p_above, ctx.R_cur.copy(), 0.35, 0.5, "move", True),
        ]


# ============================================================================ bimanual
class HoldSkill(AtomicSkill):
    name = "hold"
    category = "bimanual"
    param_model = HoldParams
    requires_holding = True
    uses_ppo = True

    def postconditions(self, params):
        return {"type": "still_held"}

    def generate(self, ctx, params):
        g = self.parse(params)
        return [
            SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 0.35, 0.5, "lift", True),
            SE3Waypoint(max(0.05, g.duration_s), ctx.p_cur.copy(), ctx.R_cur.copy(), 0.35, 0.5, "lift", True),
        ]


class HandoverSkill(AtomicSkill):
    name = "handover"
    category = "bimanual"
    param_model = HandoverParams
    requires_bimanual = True
    requires_holding = True

    def preconditions(self, ctx, params):
        base = super().preconditions(ctx, params)
        if not base.ok:
            return base
        if not ctx.other_arm_free:
            return PreconditionResult(False, "receiver hand is not free", suggest="place")
        return OK

    def postconditions(self, params):
        return {"type": "handed_over", "receiver": params.get("receiver", "left")}

    def generate(self, ctx, params):
        g = self.parse(params)
        p = np.asarray(g.p_meet, dtype=np.float64)
        return [
            SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 0.35, 0.5, "move", True),
            SE3Waypoint(0.80, p, ctx.R_cur.copy(), 0.35, 0.5, "move", True, check_arrival=True),
            SE3Waypoint(1.40, p, ctx.R_cur.copy(), 0.35, 0.5, "move", True),
            SE3Waypoint(1.70, p, ctx.R_cur.copy(), 1.00, 0.1, "release", False),
        ]


class SupportSkill(AtomicSkill):
    name = "support"
    category = "bimanual"
    param_model = SupportParams
    requires_bimanual = True
    requires_holding = False

    def default_params(self, o, ctx):
        return {"p_support": list(o.p_obj)} if o is not None else {}

    def postconditions(self, params):
        return {"type": "supported", "p_support": list(params.get("p_support", [0.0, 0.0, 0.0]))}

    def generate(self, ctx, params):
        g = self.parse(params)
        p = np.asarray(g.p_support, dtype=np.float64)
        return [
            SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 0.2, 0.2, "approach", False),
            SE3Waypoint(0.70, p + np.array([0.0, 0.0, 0.05]), np.eye(3), 0.2, 0.2, "pregrasp", False, check_arrival=True),
            SE3Waypoint(1.10, p, np.eye(3), 0.2, g.f_support, "push", False),
        ]


# ============================================================================ active perception
class InspectSkill(AtomicSkill):
    name = "inspect"
    category = "perception"
    param_model = InspectParams
    perception_only = True

    def postconditions(self, params):
        return {"type": "observation"}

    def generate(self, ctx, params):
        g = self.parse(params)
        p_obj = np.asarray(ctx.o_grasp.p_obj if ctx.o_grasp else ctx.p_cur, dtype=np.float64)
        p_view = _v3(g.p_view, p_obj + np.array([0.0, 0.0, g.view_height]))
        return [
            SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 1.0, 0.1, "approach", False),
            SE3Waypoint(0.50, p_view, ctx.R_cur.copy(), 1.0, 0.1, "pregrasp", False, check_arrival=True),
            SE3Waypoint(0.50 + g.dwell_s, p_view, ctx.R_cur.copy(), 1.0, 0.1, "pregrasp", False),
        ]


class ReobserveSkill(AtomicSkill):
    name = "reobserve"
    category = "perception"
    param_model = EmptyParams
    perception_only = True

    def postconditions(self, params):
        return {"type": "observation"}

    def generate(self, ctx, params):
        return [
            SE3Waypoint(0.00, ctx.p_cur.copy(), ctx.R_cur.copy(), 1.0, 0.1, "move", False),
            SE3Waypoint(0.10, ctx.p_cur.copy(), ctx.R_cur.copy(), 1.0, 0.1, "move", False),
        ]


# ============================================================================ recovery
class RetractSkill(AtomicSkill):
    name = "retract"
    category = "recovery"
    param_model = RetractParams

    def postconditions(self, params):
        return {"type": "at_pose"}

    def generate(self, ctx, params):
        g = self.parse(params)
        home_p = ctx.home_p if ctx.home_p is not None else ctx.p_cur
        home_R = ctx.home_R if ctx.home_R is not None else ctx.R_cur
        grip = 0.4 if ctx.holding else 1.0
        p_up = ctx.p_cur.copy()
        p_up[2] = min(max(ctx.p_cur[2] + g.lift_dz, 0.24), 0.45)
        return [
            SE3Waypoint(0.0, ctx.p_cur.copy(), ctx.R_cur.copy(), grip, 0.1, "retract", False),
            SE3Waypoint(0.35, p_up, ctx.R_cur.copy(), grip, 0.1, "retract", False),
            SE3Waypoint(0.80, np.asarray(home_p).copy(), np.asarray(home_R).copy(), grip, 0.1, "retract", False),
        ]


class ReturnHomeSkill(RetractSkill):
    name = "return_home"

    def postconditions(self, params):
        return {"type": "at_home"}


def split_segment(wps: List[SE3Waypoint], segment: str) -> List[SE3Waypoint]:
    """Split a grasp trajectory at the pregrasp waypoint (three-level control: far approach | near contact)."""
    if segment == "full":
        return wps
    idx = next((i for i, w in enumerate(wps) if w.phase == "pregrasp"), None)
    if idx is None:
        return wps
    if segment == "approach":
        return wps[: idx + 1]
    t0 = wps[idx].t_sec
    return [
        SE3Waypoint(w.t_sec - t0, w.position, w.rotation, w.grip_width, w.nominal_force, w.phase, w.check_contact, w.check_arrival)
        for w in wps[idx:]
    ]


SKILL_CLASSES: Tuple[Type[AtomicSkill], ...] = (
    GraspSkill, PlaceSkill, ReleaseSkill,
    PushSkill, PullSkill, SlideSkill,
    AlignSkill, InsertSkill, RotateSkill, PressSkill,
    TiltSkill, PourSkill,
    HoldSkill, HandoverSkill, SupportSkill,
    InspectSkill, ReobserveSkill,
    RegraspSkill, RetractSkill, ReturnHomeSkill,
)


# ============================================================================ library facade
class AtomicSkillLibrary:
    """Registry of the 20 parameterized skills + legacy alias resolution + SkillCommand packing."""

    GRASP_MODE_NAMES = {"top": "top_grasp", "side": "side_grasp", "tilted": "tilted_grasp", "pinch": "pinch_grasp"}

    def __init__(self, default_tilted_deg: float = 71.0) -> None:
        self.default_tilted_deg = float(default_tilted_deg)
        self._cmd_counter = 0
        self.registry: Dict[str, AtomicSkill] = {cls.name: cls() for cls in SKILL_CLASSES}
        missing = set(CANONICAL_SKILLS) - set(self.registry)
        if missing:
            raise RuntimeError(f"Skill registry missing canonical skills: {sorted(missing)}")

    # ---- resolution
    def resolve(self, skill_name: str, params: Optional[Dict[str, Any]] = None) -> Tuple[AtomicSkill, Dict[str, Any]]:
        """Map a (possibly legacy) name to its canonical skill and merged parameters."""
        params = dict(params or {})
        if skill_name in LEGACY_SKILL_ALIASES:
            canon, implied = LEGACY_SKILL_ALIASES[skill_name]
            for k, v in implied.items():
                params.setdefault(k, v)
            # legacy name defines the mode; never let stale params override it
            if "mode" in implied:
                params["mode"] = implied["mode"]
            return self.registry[canon], params
        if skill_name not in self.registry:
            raise ValueError(f"Unsupported atomic skill: '{skill_name}'")
        return self.registry[skill_name], params

    def get(self, name: str) -> AtomicSkill:
        return self.resolve(name)[0]

    def names(self) -> List[str]:
        return list(self.registry)

    def is_preparatory(self, skill_name: str, params: Optional[Dict[str, Any]] = None) -> bool:
        skill, merged = self.resolve(skill_name, params)
        return bool(skill.preparatory or merged.get("preparatory", False))

    def check_preconditions(self, skill_name: str, ctx: SkillContext, params: Dict[str, Any]) -> PreconditionResult:
        skill, merged = self.resolve(skill_name, params)
        try:
            return skill.preconditions(ctx, merged)
        except Exception as exc:  # malformed params are a precondition failure, never a crash
            return PreconditionResult(False, f"invalid parameters for '{skill_name}': {exc}")

    def postconditions(self, skill_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        skill, merged = self.resolve(skill_name, params)
        return skill.postconditions(merged)

    def next_cmd_id(self) -> int:
        self._cmd_counter += 1
        return self._cmd_counter

    # ---- command building
    def build_command(
        self,
        skill_name: str,
        params: Dict[str, Any],
        p_cur: np.ndarray,
        R_cur: np.ndarray,
        o_grasp: GraspObjectState,
        enable_ppo_residual: bool = True,
        ctx: Optional[SkillContext] = None,
        segment: str = "full",
    ) -> SkillCommand:
        """Dispatch the strongly typed skill generator and pack into a SkillCommand."""
        skill, merged = self.resolve(skill_name, params)
        if skill.name in ("grasp", "regrasp"):
            merged.setdefault("p_obj", list(o_grasp.p_obj))
            merged.setdefault("yaw", o_grasp.yaw_rad())
            merged.setdefault("grip_width", self._default_grip_width(o_grasp))
            merged.setdefault("f_nom", 0.48)
            if merged.get("mode") == "tilted":
                merged.setdefault("tilt_deg", self.default_tilted_deg)
            if merged.get("mode") == "pinch":
                merged.setdefault("grip_width", 0.14)
        ctx = ctx or SkillContext(p_cur=np.asarray(p_cur, dtype=np.float64), R_cur=np.asarray(R_cur, dtype=np.float64), o_grasp=o_grasp)
        ctx.p_cur = np.asarray(p_cur, dtype=np.float64)
        ctx.R_cur = np.asarray(R_cur, dtype=np.float64)
        if ctx.o_grasp is None:
            ctx.o_grasp = o_grasp
        if skill.name in ("grasp", "regrasp"):
            wps = skill.generate(ctx, merged, segment=segment)  # type: ignore[call-arg]
        else:
            wps = skill.generate(ctx, merged)
        is_prep = bool(skill.preparatory or merged.get("preparatory", False))
        target = merged.get("p_obj") or merged.get("p_dst") or merged.get("p_hole") or list(o_grasp.p_obj)
        termination = dict(skill.termination(merged))
        if segment == "approach":
            termination["verify_lift"] = False  # free-space approach segment: no lift verification
        return SkillCommand(
            cmd_id=self.next_cmd_id(),
            skill_name=skill_name,
            waypoints=wps,
            o_grasp_compact=o_grasp.to_compact_vector(),
            target_obj_pos=np.asarray(target, dtype=np.float64).copy(),
            enable_ppo_residual=bool(enable_ppo_residual and skill.uses_ppo and not is_prep and segment != "approach"),
            is_preparatory=is_prep,
            skill_params=merged,
            termination=termination,
            action_mask=skill.action_mask.copy(),
        )

    def build_safe_retract(
        self, p_cur: np.ndarray, R_cur: np.ndarray, home_p: np.ndarray, home_R: np.ndarray
    ) -> SkillCommand:
        """Deterministic vertical lift + return to safe home pose (PPO residual disabled)."""
        p_up = p_cur.copy()
        p_up[2] = min(max(p_cur[2] + 0.12, 0.24), 0.45)
        wps = [
            SE3Waypoint(0.0, p_cur.copy(), R_cur.copy(), 1.0, 0.1, "retract", False),
            SE3Waypoint(0.35, p_up, R_cur.copy(), 1.0, 0.1, "retract", False),
            SE3Waypoint(0.80, home_p.copy(), home_R.copy(), 1.0, 0.1, "retract", False),
        ]
        return SkillCommand(
            cmd_id=self.next_cmd_id(),
            skill_name="safe_retract",
            waypoints=wps,
            o_grasp_compact=np.zeros(4, dtype=np.float32),
            target_obj_pos=home_p.copy(),
            enable_ppo_residual=False,
            is_preparatory=True,
        )

    @staticmethod
    def _default_grip_width(o_grasp: GraspObjectState) -> float:
        # Target normalized grip closure slightly tighter than object minor width (max open 0.095 m)
        target_m = max(0.012, min(o_grasp.dims[1] * 0.72, 0.075))
        return float(np.clip(target_m / 0.095, 0.12, 0.68))

    # ---- legacy direct generators (v6.0 API kept for scripts / benchmarks)
    def top_grasp(self, p_cur, R_cur, p_obj, yaw, grip_width, f_nom):
        return GraspSkill._top(p_cur, R_cur, p_obj, yaw, grip_width, f_nom)

    def side_grasp(self, p_cur, R_cur, p_obj, yaw, pitch, grip_width, f_nom):
        return GraspSkill._side(p_cur, R_cur, p_obj, yaw, pitch, grip_width, f_nom)

    def tilted_grasp(self, p_cur, R_cur, p_obj, yaw, tilt_deg, grip_width, f_nom):
        return GraspSkill._tilted(p_cur, R_cur, p_obj, yaw, tilt_deg, grip_width, f_nom)

    def pinch_grasp(self, p_cur, R_cur, p_obj, yaw, grip_width, f_nom):
        return GraspSkill._pinch(p_cur, R_cur, p_obj, yaw, grip_width, f_nom)

    def push_align(self, p_cur, R_cur, p_start, p_end, push_force):
        ctx = SkillContext(p_cur=p_cur, R_cur=R_cur)
        return self.registry["push"].generate(ctx, {"p_start": list(p_start), "p_end": list(p_end), "push_force": push_force})

    def place_controlled(self, p_cur, R_cur, p_dst, yaw, f_release):
        ctx = SkillContext(p_cur=p_cur, R_cur=R_cur)
        return self.registry["place"].generate(ctx, {"p_dst": list(p_dst), "yaw": yaw, "f_release": f_release})
