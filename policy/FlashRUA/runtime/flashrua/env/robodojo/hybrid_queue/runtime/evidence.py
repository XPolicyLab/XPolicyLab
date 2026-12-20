"""Per-Line Evidence Contracts & Just-In-Time (JIT) 3D Pose Re-Binding.

Core distinction from desktop CUA streaming and turn-blocking robot queues:
- Every streamed DSL line enters as a candidate bound to `(epoch, plan_snapshot)`.
- At exact dispatch time (after earlier primitives finish physically), EvidenceAdmission:
  1. Checks epoch validity (stale epochs are instantly rejected).
  2. Checks object ref freshness in the LIVE SceneSnapshot:
     - If object drifted <= `rebind_tol_m`: JIT re-binds live 3D coordinates (0 planner wakeups!).
     - If object drifted > `rebind_tol_m` or incarnation changed or track lost: triggers
       `stale_target` epoch invalidation -> revokes remaining candidates & replans!
  3. Resolves symbolic affordances (`pregrasp`, `grasp`, `preplace`, `support`, `handle`)
     into concrete 3D world targets using geometry (center, z_top, rim for hollow bowls/mugs).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from ..commands import Command
from ..types import ProprioState, SceneElement, SceneSnapshot

HOLLOW_HINTS = ("bowl", "mug", "cup", "ramekin", "basket", "caddy", "plate")
_HOLLOW_TOKENS = frozenset(HOLLOW_HINTS)
_CLOSED_VESSEL_TOKENS = frozenset({"moka", "coffee", "espresso"})
_RECEPTACLE_TOKENS = frozenset({"basket", "caddy", "compartment", "bin", "container", "bucket"})
_SINGULAR_KEEP = frozenset({"scissors", "glasses", "grapes", "noodles", "pliers", "tweezers", "tongs", "compass"})


def _label_tokens(label: str) -> set[str]:
    out: set[str] = set()
    for tok in re.findall(r"[a-z]+", label.lower()):
        out.add(tok)
        if tok in _SINGULAR_KEEP or len(tok) <= 3:
            continue
        if tok.endswith(("xes", "shes", "ches")):
            out.add(tok[:-2])
        elif tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
            out.add(tok[:-1])
    return out


def _is_rim_grasp_label(label: str) -> bool:
    toks = _label_tokens(label)
    if toks & _CLOSED_VESSEL_TOKENS:
        return False
    return bool(toks & _HOLLOW_TOKENS)


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def resolve_affordance_pose(
    el: SceneElement,
    affordance: str,
    *,
    held_grasp_offset_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[tuple[float, float, float], float | None]:
    """Map a grounded 3D SceneElement + affordance into (target_xyz, optional_yaw_deg).

    For hollow containers (bowls, mugs, baskets), aligns jaw closing axis radially
    across the rim wall (one finger inside, one outside) purely from RGB-D geometry.
    For placement (`preplace`/`support`), compensates by the rigid grasp-to-center XY
    offset recorded in the `close` Execution Receipt so the held object's center
    lands squarely over the support center.
    """
    cx, cy, cz = el.center_xyz
    rx, ry, rz = el.rim_xyz
    z_top = max(float(el.z_top), float(el.z_min))
    z_min = min(float(el.z_top), float(el.z_min))
    dz = max(0.0, z_top - z_min)
    is_hollow = _is_rim_grasp_label(el.label)

    radial_yaw: float | None = None
    if is_hollow:
        ux, uy = rx - cx, ry - cy
        if math.hypot(ux, uy) > 0.015:
            # jaw vector is [-sin(yaw), cos(yaw)]; align with radial vector (ux, uy)
            yaw = math.degrees(math.atan2(-ux, uy))
            radial_yaw = round(((yaw + 90.0) % 180.0) - 90.0, 1)

    # Slight damping (0.85) accounts for natural inward swing of rim-grasped hollow objects under gravity
    ox = max(-0.08, min(0.08, 0.85 * float(held_grasp_offset_xy[0])))
    oy = max(-0.08, min(0.08, 0.85 * float(held_grasp_offset_xy[1])))

    if affordance == "pregrasp":
        gx, gy = (rx, ry) if is_hollow else (cx, cy)
        return (round(gx, 4), round(gy, 4), round(max(z_top + 0.09, cz + 0.11), 4)), radial_yaw
    if affordance == "grasp":
        if is_hollow:
            # Continuous rim-grasp depth ramp bounded by gripper finger clearance
            rim_depth = min(0.034, max(0.010, 0.65 * dz))
            grasp_z = z_top - rim_depth
            return (round(rx, 4), round(ry, 4), round(grasp_z, 4)), radial_yaw
        # Continuous solid grasp depth ramp bounded by gripper finger clearance
        solid_depth = min(0.028, max(0.015, 0.35 * dz))
        solid_z = z_top - solid_depth
        return (round(cx, 4), round(cy, 4), round(solid_z, 4)), None
    if affordance == "preplace":
        return (round(cx + ox, 4), round(cy + oy, 4), round(z_top + 0.15, 4)), None
    if affordance == "support":
        is_receptacle = bool(_label_tokens(el.label) & _RECEPTACLE_TOKENS)
        sup_z = z_top + (0.025 if is_receptacle else 0.045)
        return (round(cx + ox, 4), round(cy + oy, 4), round(sup_z, 4)), None
    if affordance == "handle":
        return (round(cx, 4), round(cy, 4), round(cz, 4)), None
    return (round(cx, 4), round(cy, 4), round(cz, 4)), None


def resolve_affordance_xyz(el: SceneElement, affordance: str) -> tuple[float, float, float]:
    xyz, _ = resolve_affordance_pose(el, affordance)
    return xyz


@dataclass(frozen=True)
class AdmittedAction:
    ok: bool
    cmd: Command
    target_xyz: tuple[float, float, float] | None = None
    target_yaw_deg: float | None = None
    rebound_drift_m: float = 0.0
    reason: str = ""
    invalidate_epoch: bool = False


class EvidenceAdmission:
    """Validates per-line evidence contracts and performs JIT 3D pose re-binding."""

    def __init__(
        self,
        *,
        rebind_pregrasp_m: float = 0.06,
        rebind_grasp_m: float = 0.035,
        rebind_place_m: float = 0.055,
        max_evidence_age_s: float = 120.0,
        global_invalidation_only: bool = False,
        default_push_z_m: float = 0.790,
    ) -> None:
        self.rebind_pregrasp_m = rebind_pregrasp_m
        self.rebind_grasp_m = rebind_grasp_m
        self.rebind_place_m = rebind_place_m
        self.max_evidence_age_s = max_evidence_age_s
        self.global_invalidation_only = global_invalidation_only
        self.default_push_z_m = default_push_z_m

    def _tol_for(self, cmd: Command) -> float:
        aff = cmd.args.get("affordance", "")
        if aff == "grasp":
            return self.rebind_grasp_m
        if aff in ("preplace", "support"):
            return self.rebind_place_m
        return self.rebind_pregrasp_m

    def admit(
        self,
        cmd: Command,
        *,
        plan_snapshot: SceneSnapshot,
        live_snapshot: SceneSnapshot,
        live_proprio: ProprioState | None,
        now_t: float,
        held_grasp_offset_xy: tuple[float, float] = (0.0, 0.0),
    ) -> AdmittedAction:
        # Global invalidation ablation mode: reject whenever any scene snapshot version advanced
        if self.global_invalidation_only and live_snapshot.snapshot_id != plan_snapshot.snapshot_id and cmd.mutating:
            return AdmittedAction(
                ok=False,
                cmd=cmd,
                reason=f"global_invalidation: snapshot advanced {plan_snapshot.snapshot_id}->{live_snapshot.snapshot_id}",
                invalidate_epoch=True,
            )

        v, a = cmd.verb, cmd.args
        if v == "reach":
            ref = a["ref"]
            oid = a["obj_id"]
            plan_el = plan_snapshot.get(ref) or plan_snapshot.by_obj_id(oid)
            live_el = live_snapshot.get(ref) or live_snapshot.by_obj_id(oid)
            if live_el is None or not live_el.visible:
                return AdmittedAction(
                    ok=False,
                    cmd=cmd,
                    reason=f"stale_target: {ref} no longer present in live scene table",
                    invalidate_epoch=True,
                )
            if live_el.incarnation != a["incarnation"]:
                return AdmittedAction(
                    ok=False,
                    cmd=cmd,
                    reason=f"stale_target: {ref} incarnation bumped to {live_el.ref}",
                    invalidate_epoch=True,
                )
            age = now_t - live_el.measured_t
            if age > self.max_evidence_age_s:
                return AdmittedAction(
                    ok=False,
                    cmd=cmd,
                    reason=f"stale_evidence: {ref} age {age:.1f}s > {self.max_evidence_age_s}s",
                    invalidate_epoch=True,
                )
            drift = _dist3(plan_el.center_xyz, live_el.center_xyz) if plan_el is not None else 0.0
            tol = self._tol_for(cmd)
            # One-time verified monocular->stereo calibration shift is admitted within separate XY/Z bounds
            # without false disturbance invalidation; post-calibration shifts keep strict disturbance tol.
            is_stereo_cal = (
                plan_el is not None
                and plan_el.provenance in ("monocular_prior", "provisional_release")
                and live_el.provenance == "stereo_verified"
            )
            if is_stereo_cal:
                xy_shift = math.hypot(
                    live_el.center_xyz[0] - plan_el.center_xyz[0],
                    live_el.center_xyz[1] - plan_el.center_xyz[1],
                )
                z_shift = abs(live_el.center_xyz[2] - plan_el.center_xyz[2])
                xy_lim = 0.055 if plan_el.provenance == "provisional_release" else 0.08
                z_lim = 0.06 if plan_el.provenance == "provisional_release" else 0.10
                if xy_shift > xy_lim or z_shift > z_lim:
                    return AdmittedAction(
                        ok=False,
                        cmd=cmd,
                        rebound_drift_m=drift,
                        reason=f"stale_target: {ref} stereo calibration shifted xy={xy_shift*100:.1f}cm z={z_shift*100:.1f}cm",
                        invalidate_epoch=True,
                    )
            elif drift > tol:
                return AdmittedAction(
                    ok=False,
                    cmd=cmd,
                    rebound_drift_m=drift,
                    reason=f"stale_target: {ref} shifted {drift*100:.1f}cm > {tol*100:.1f}cm tol",
                    invalidate_epoch=True,
                )
            xyz, yaw_deg = resolve_affordance_pose(
                live_el, a["affordance"], held_grasp_offset_xy=held_grasp_offset_xy
            )
            return AdmittedAction(ok=True, cmd=cmd, target_xyz=xyz, target_yaw_deg=yaw_deg, rebound_drift_m=drift)

        if v in ("press", "pour", "pick", "pick_rim", "pick_side", "place", "servo"):
            ref = a.get("ref")
            if ref is None:
                if v in ("place", "pick"):
                    return AdmittedAction(
                        ok=True,
                        cmd=cmd,
                        target_xyz=(round(float(a["x"]), 4), round(float(a["y"]), 4), round(float(a["z"]), 4)),
                        target_yaw_deg=float(a["yaw_deg"]) if a.get("yaw_deg") is not None else None,
                    )
                if v == "servo":
                    txyz = (
                        (round(float(a["x"]), 4), round(float(a["y"]), 4), round(float(a["z"]), 4))
                        if "x" in a
                        else None
                    )
                    return AdmittedAction(ok=True, cmd=cmd, target_xyz=txyz)
                return AdmittedAction(ok=False, cmd=cmd, reason=f"{v} requires object ref", invalidate_epoch=False)
            oid = a["obj_id"]
            plan_el = plan_snapshot.get(ref) or plan_snapshot.by_obj_id(oid)
            live_el = live_snapshot.get(ref) or live_snapshot.by_obj_id(oid)
            if live_el is None or not live_el.visible:
                return AdmittedAction(
                    ok=False,
                    cmd=cmd,
                    reason=f"stale_target: {ref} no longer present in live scene table",
                    invalidate_epoch=True,
                )
            if live_el.incarnation != a["incarnation"]:
                return AdmittedAction(
                    ok=False,
                    cmd=cmd,
                    reason=f"stale_target: {ref} incarnation bumped to {live_el.ref}",
                    invalidate_epoch=True,
                )
            age = now_t - live_el.measured_t
            if age > self.max_evidence_age_s:
                return AdmittedAction(
                    ok=False,
                    cmd=cmd,
                    reason=f"stale_evidence: {ref} age {age:.1f}s > {self.max_evidence_age_s}s",
                    invalidate_epoch=True,
                )
            drift = _dist3(plan_el.center_xyz, live_el.center_xyz) if plan_el is not None else 0.0
            is_stereo_cal = (
                plan_el is not None
                and plan_el.provenance in ("monocular_prior", "provisional_release")
                and live_el.provenance == "stereo_verified"
            )
            if v in ("pour", "place"):
                tol = self.rebind_place_m
            elif v == "servo":
                tol = self.rebind_pregrasp_m
            else:
                tol = self.rebind_grasp_m
            if is_stereo_cal:
                xy_shift = math.hypot(
                    live_el.center_xyz[0] - plan_el.center_xyz[0],
                    live_el.center_xyz[1] - plan_el.center_xyz[1],
                )
                z_shift = abs(live_el.center_xyz[2] - plan_el.center_xyz[2])
                xy_lim = 0.055 if plan_el.provenance == "provisional_release" else 0.08
                z_lim = 0.06 if plan_el.provenance == "provisional_release" else 0.10
                if xy_shift > xy_lim or z_shift > z_lim:
                    return AdmittedAction(
                        ok=False,
                        cmd=cmd,
                        rebound_drift_m=drift,
                        reason=f"stale_target: {ref} stereo calibration shifted xy={xy_shift*100:.1f}cm z={z_shift*100:.1f}cm",
                        invalidate_epoch=True,
                    )
            elif drift > tol:
                return AdmittedAction(
                    ok=False,
                    cmd=cmd,
                    rebound_drift_m=drift,
                    reason=f"stale_target: {ref} shifted {drift*100:.1f}cm > {tol*100:.1f}cm tol",
                    invalidate_epoch=True,
                )
            if v == "place":
                xyz, yaw_deg = resolve_affordance_pose(
                    live_el, "support", held_grasp_offset_xy=held_grasp_offset_xy
                )
                return AdmittedAction(ok=True, cmd=cmd, target_xyz=xyz, target_yaw_deg=yaw_deg, rebound_drift_m=drift)
            if v in ("pick", "pick_rim"):
                xyz, yaw_deg = resolve_affordance_pose(live_el, "grasp")
                return AdmittedAction(ok=True, cmd=cmd, target_xyz=xyz, target_yaw_deg=yaw_deg, rebound_drift_m=drift)
            if v == "pick_side":
                cx, cy, cz = live_el.center_xyz
                return AdmittedAction(
                    ok=True,
                    cmd=cmd,
                    target_xyz=(round(cx, 4), round(cy, 4), round(cz, 4)),
                    rebound_drift_m=drift,
                )
            cx, cy, _ = live_el.center_xyz
            return AdmittedAction(
                ok=True,
                cmd=cmd,
                target_xyz=(round(cx, 4), round(cy, 4), round(float(live_el.z_top), 4)),
                rebound_drift_m=drift,
            )

        if v == "push":
            pz = float(a["z"]) if a.get("z") is not None else self.default_push_z_m
            return AdmittedAction(ok=True, cmd=cmd, target_xyz=(round(float(a["x1"]), 4), round(float(a["y1"]), 4), round(pz, 4)))

        if v in ("tilt", "arm", "handover", "home", "wait"):
            return AdmittedAction(ok=True, cmd=cmd)

        if v in ("close", "open"):
            ref = a.get("ref")
            if ref is not None:
                oid = a["obj_id"]
                live_el = live_snapshot.get(ref) or live_snapshot.by_obj_id(oid)
                if live_el is None or not live_el.visible:
                    return AdmittedAction(
                        ok=False,
                        cmd=cmd,
                        reason=f"stale_target: {ref} missing before {v}",
                        invalidate_epoch=True,
                    )
                if live_el.incarnation != a["incarnation"]:
                    return AdmittedAction(
                        ok=False,
                        cmd=cmd,
                        reason=f"stale_target: {ref} incarnation bumped to {live_el.ref}",
                        invalidate_epoch=True,
                    )
            return AdmittedAction(ok=True, cmd=cmd, target_xyz=None)

        if v == "move":
            return AdmittedAction(
                ok=True,
                cmd=cmd,
                target_xyz=(a["x"], a["y"], a["z"]),
                target_yaw_deg=float(a["yaw_deg"]) if a.get("yaw_deg") is not None else None,
            )

        if v == "pose":
            return AdmittedAction(
                ok=True,
                cmd=cmd,
                target_xyz=(a["x"], a["y"], a["z"]),
                target_yaw_deg=float(a["yaw_deg"]),
            )

        if v == "dual_move":
            # Safety gate validates midpoint/left target; executor validates both arms independently.
            return AdmittedAction(
                ok=True,
                cmd=cmd,
                target_xyz=(a["lx"], a["ly"], a["lz"]),
            )

        if v == "delta":
            if live_proprio is None:
                return AdmittedAction(ok=False, cmd=cmd, reason="no proprio for delta", invalidate_epoch=True)
            ex, ey, ez = live_proprio.eef_pos
            return AdmittedAction(ok=True, cmd=cmd, target_xyz=(ex + a["x"], ey + a["y"], ez + a["z"]))

        if v == "lift":
            if live_proprio is None:
                return AdmittedAction(ok=False, cmd=cmd, reason="no proprio for lift", invalidate_epoch=True)
            ex, ey, ez = live_proprio.eef_pos
            return AdmittedAction(ok=True, cmd=cmd, target_xyz=(ex, ey, ez + a["dz"]))

        if v == "skill":
            ref = a.get("ref")
            if ref is not None:
                oid = a["obj_id"]
                plan_el = plan_snapshot.get(ref) or plan_snapshot.by_obj_id(oid)
                live_el = live_snapshot.get(ref) or live_snapshot.by_obj_id(oid)
                if live_el is None or not live_el.visible:
                    return AdmittedAction(
                        ok=False,
                        cmd=cmd,
                        reason=f"stale_target: {ref} missing before skill launch",
                        invalidate_epoch=True,
                    )
                if live_el.incarnation != a["incarnation"]:
                    return AdmittedAction(
                        ok=False,
                        cmd=cmd,
                        reason=f"stale_target: {ref} incarnation bumped to {live_el.ref}",
                        invalidate_epoch=True,
                    )
                age = now_t - live_el.measured_t
                if age > self.max_evidence_age_s:
                    return AdmittedAction(
                        ok=False,
                        cmd=cmd,
                        reason=f"stale_evidence: {ref} age {age:.1f}s > {self.max_evidence_age_s}s",
                        invalidate_epoch=True,
                    )
                drift = _dist3(plan_el.center_xyz, live_el.center_xyz) if plan_el is not None else 0.0
                if drift > self.rebind_pregrasp_m:
                    return AdmittedAction(
                        ok=False,
                        cmd=cmd,
                        rebound_drift_m=drift,
                        reason=f"stale_target: {ref} shifted {drift*100:.1f}cm > {self.rebind_pregrasp_m*100:.1f}cm",
                        invalidate_epoch=True,
                    )
                return AdmittedAction(ok=True, cmd=cmd, target_xyz=live_el.center_xyz, rebound_drift_m=drift)
            return AdmittedAction(ok=True, cmd=cmd, target_xyz=None)

        return AdmittedAction(ok=True, cmd=cmd, target_xyz=None)
