"""RoboDojo host-side motion, grasping, and calibrated perception tools.

Computed in the host from public observations and commanded through the
joint-action interface:

``move_pose``    the grasp point to a position AND an orientation, along a straight line,
                 with the host's own IK (:mod:`.robodojo_kinematics`);
``grip``         a full gripper stroke, repeated until the fingers stop, with what they hold;
``locate``       an object's 3D extent, heading and top from its masks;
``home``         the joints the episode started with (:func:`home`).

Stateful tools record a step envelope after execution; each native action is
one ``env.step``.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Sequence
from functools import partial
from typing import Any

import numpy as np

from ..robodojo import HOME_MAX_ACTIONS, HOME_TOL_RAD
from . import robodojo_kinematics as kin
from . import robodojo_sight as sight

ARMS = kin.ARMS
#: Maximum extra native actions after trajectory end while joints converge to the target.
MAX_SETTLE_ACTIONS = 6
SETTLE_ERR_RAD = 0.01
SETTLE_STILL_RAD = 0.005
#: The motion has arrived when the grasp point is this close (metres) and turned this little.
ARRIVE_M = 0.01
ARRIVE_DEG = 5.0
#: A gripper stroke stops when the opening changes less than this in one action.
GRIP_STILL = 0.004
GRIP_MAX_ACTIONS = 10
#: Uniform joint/Cartesian cadence parameters (scaled by speed, capped for kinematic safety).
JOINT_STEP_RAD = 0.20
JOINT_STEP_MAX_RAD = 0.35
LINE_STEP_M = 0.025
LINE_STEP_DEG = 8.0
#: Control step period (seconds) of the 25 Hz ARX-X5 action interface, used to compute
#: proprioceptive peak TCP speed from consecutive FK joint readings.
ACTION_DT_S = 0.04
#: ``locate`` measures a footprint on a grid this fine (metres), one point per occupied cell.
FOOTPRINT_CELL_M = 0.002
#: Variance ratio above which a footprint is aligned to its principal axis rather than min-area rect.
LONG_FOOTPRINT = 1.4
#: Tail percentage trimmed at either end when measuring 2D footprint extents.
FOOTPRINT_TRIM = 0.5
#: Pixel spacing for cross-view epipolar point prompts and probe pixel-match radius.
SEED_APART_PX = 6
#: Thresholds to reject masks lying predominantly on the projected public URDF robot outline.
ROBOT_MASK_SCORE = 0.5
ROBOT_MASK_SHARE = 0.5
#: Margin outside the public table top bounds beyond which a detection is rejected as off-table.
OFF_TABLE_M = 0.02
#: Share of a mask's rim lying on the projected robot outline indicating arm occlusion.
HIDDEN_RIM_SHARE = 0.15
RIM_PX = 3
PROBE_REACH_PX = 2.5
PROBE_TABLE_SHARE = 0.25
#: Minimum physical jaw gap (metres, via public URDF stroke ``kin.GRIPPER_MAX_SPAN_M = 0.088`` m)
#: to report ``holding=True`` after a close command; raw ``opening`` and ``width_m`` are always returned.
GRIP_MIN_GAP_M = 0.001


# ---------------------------------------------------------------------------
# observation and action plumbing
# ---------------------------------------------------------------------------


def _obs(primitives: Any) -> dict[str, Any]:
    obs = primitives.env.get_obs()
    primitives._last_obs = obs
    return obs


def _joints(state: dict[str, Any], arm: str) -> list[float]:
    return [float(v) for v in state[f"{arm}_arm_joint_state"]]


def _opening(state: dict[str, Any], arm: str) -> float:
    value = state.get(f"{arm}_ee_joint_state")
    for _ in range(4):
        if value is None or isinstance(value, (int, float)):
            break
        try:
            value = next(iter(value))
        except (TypeError, StopIteration):
            break
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _command(gripper: Any) -> float | None:
    """1 (close) -> 0.0, -1 (open) -> 1.0, 0 / None (keep) -> None."""

    if gripper is None:
        return None
    g = float(gripper)
    if g > 0:
        return 0.0
    if g < 0:
        return 1.0
    return None


def _act(
    primitives: Any,
    state: dict[str, Any],
    joints: dict[str, Sequence[float]],
    grips: dict[str, float | None],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One native action: the arms named in ``joints`` to those angles, the others held."""

    action: dict[str, list[float]] = {}
    for arm in ARMS:
        q = joints.get(arm)
        action[f"{arm}_arm_joint_state"] = [
            float(v) for v in (q if q is not None else _joints(state, arm))
        ]
        g = grips.get(arm)
        if g is None:
            g = _keep(primitives, state, arm)
        _remember(primitives, arm, g)
        action[f"{arm}_ee_joint_state"] = [float(g)]
    _obs_step, _reward, _done, info = primitives.env.step(action)
    obs = _obs(primitives)
    return obs["state"], (info.get("status") or {}) if isinstance(info, dict) else {}


def _remember(primitives: Any, arm: str, command: float) -> None:
    commands = getattr(primitives, "_grip_commands", None)
    if commands is None:
        commands = {}
        try:
            primitives._grip_commands = commands
        except AttributeError:  # an object that takes no attributes: KEEP measures, as before
            return
    commands[arm] = float(command)


def _keep(primitives: Any, state: dict[str, Any], arm: str) -> float:
    """Choose the gripper command that maintains the current grasp.

    Reusing the last command helps maintain grip pressure. Commanding the
    measured opening can relax the grip when an object holds the fingers apart.
    Without a previous command, use the measured opening. If the fingers move
    substantially, account for the measured opening and the last close command.
    """

    measured = _opening(state, arm)
    last = (getattr(primitives, "_grip_commands", None) or {}).get(arm)
    if last is None:
        return measured
    if last <= 0.05:  # last told to close
        return 0.0 if measured < 0.95 else measured
    if abs(measured - last) <= 0.08:
        return last
    return 0.0 if measured < last else measured


def _spent(status: dict[str, Any]) -> bool:
    return bool(status.get("over"))


def _tcp(arm: str, q: Sequence[float]) -> list[float]:
    return [round(float(v), 4) for v in kin.tcp(kin.fk(arm, q))]


def _pose_summary(arm: str, q: Sequence[float]) -> dict[str, Any]:
    pose = kin.fk(arm, q)
    pitch, yaw, roll = kin.angles(pose[:3, :3])
    return {
        "xyz": [round(float(v), 4) for v in kin.tcp(pose)],
        "pitch": round(pitch, 1),
        "yaw": round(yaw, 1),
        "roll": round(roll, 1),
    }


# ---------------------------------------------------------------------------
# motion
# ---------------------------------------------------------------------------


def _target(arm: str, q: Sequence[float], xyz, pitch, yaw, roll) -> tuple[np.ndarray, tuple]:
    cur = kin.angles(kin.fk(arm, q)[:3, :3])
    want = tuple(
        float(v) if v is not None else c for v, c in zip((pitch, yaw, roll), cur, strict=True)
    )
    t = np.eye(4)
    t[:3, :3] = kin.orientation(*want)
    t[:3, 3] = [float(v) for v in xyz]
    return t, want


def _joint_path_clear(arm: str, q0: Sequence[float], q1: Sequence[float]) -> bool:
    a, b = np.asarray(q0, float), np.asarray(q1, float)
    return all(
        not kin.clearance_violations(arm, a + (b - a) * t) for t in np.linspace(0, 1, 11)[1:]
    )


def _pose_of(arm: str, q: Sequence[float]) -> np.ndarray:
    """The grasp-point pose (rotation of link6, position of the grasp point) of joints ``q``."""

    t = kin.fk(arm, q)
    out = np.eye(4)
    out[:3, :3] = t[:3, :3]
    out[:3, 3] = kin.tcp(t)
    return out


def _plan(
    arm: str,
    q: Sequence[float],
    target: np.ndarray,
    path: str,
    start_joints,
    *,
    speed: float = 1.0,
    stop_on_contact: bool = True,
) -> tuple[list, str | None, str | None, str | None]:
    """(joint waypoints, the path taken, why nothing can be done, a note) for one target pose.

    Requires an exact, collision-free IK solution (no near-miss substitution) and plans at a
    uniform Cartesian/joint cadence scaled cleanly by ``speed``.
    """
    del stop_on_contact
    res = kin.best_solution(arm, target, q, extra_seeds=[start_joints[arm]])
    if not res.ok:
        return [], None, _unreachable(res), None
    if res.collides:
        return [], None, "every solution puts part of the arm into the table", None
    spd = max(0.5, min(2.5, float(speed)))
    step_rad = min(JOINT_STEP_MAX_RAD, JOINT_STEP_RAD * spd)
    if path in ("line", "auto"):
        ways, why = kin.line_path(
            arm, q, target, step_m=LINE_STEP_M * spd, step_deg=LINE_STEP_DEG * spd
        )
        if why is None:
            return _followable(q, ways, step_rad=step_rad, final_step_rad=step_rad), "line", None, None
        if path == "line":
            return [], "line", why + " (the target itself is reachable: path='auto' swings)", None
    if not _joint_path_clear(arm, q, res.q):
        return [], "joint", "the joint-space swing to this pose passes through the table", None
    return _followable(q, [res.q], step_rad=step_rad, final_step_rad=step_rad), "joint", None, None


def _unreachable(res: kin.IKResult) -> str:
    return (
        f"out of reach: the closest pose the arm can take is {res.pos_err_m:.3f} m and "
        f"{res.rot_err_deg:.0f} deg away"
    )


def _alternatives(
    arm: str,
    q: Sequence[float],
    xyz: Sequence[float],
    want: tuple,
    start_joints,
    *,
    state: dict[str, Any] | None = None,
) -> tuple[list[str], bool]:
    """Nearby poses that ARE reachable: other arm check, pitch/height options, or closer point."""

    def ok_arm(check_arm: str, check_q: Sequence[float], p: tuple[float, float, float], angles: tuple[float, float, float]) -> bool:
        t = np.eye(4)
        t[:3, :3] = kin.orientation(*angles)
        t[:3, 3] = p
        res = kin.best_solution(check_arm, t, check_q, extra_seeds=[start_joints[check_arm]])
        return res.ok and not res.collides

    def ok(p: tuple[float, float, float], angles: tuple[float, float, float]) -> bool:
        return ok_arm(arm, q, p, angles)

    out = []
    pitch, yaw, roll = want
    other_arm = "right" if arm == "left" else "left"
    other_q = _joints(state, other_arm) if state is not None else start_joints[other_arm]
    other_ok = ok_arm(other_arm, other_q, tuple(xyz), want)
    other_pose_hint = f"pitch={pitch:.0f}, yaw={yaw:.0f}"
    if not other_ok:
        for p_try in (75.0, 60.0, 45.0, 30.0):
            if ok_arm(other_arm, other_q, tuple(xyz), (p_try, yaw, roll)):
                other_ok = True
                other_pose_hint = f"pitch={p_try:.0f}, yaw={yaw:.0f}"
                break
        if not other_ok:
            for p_try in (75.0, 60.0, 45.0):
                for dy in (-45.0, 45.0, 90.0, -90.0):
                    y_try = ((yaw + dy + 180.0) % 360.0) - 180.0
                    if ok_arm(other_arm, other_q, tuple(xyz), (p_try, y_try, roll)):
                        other_ok = True
                        other_pose_hint = f"pitch={p_try:.0f}, yaw={y_try:.0f}"
                        break
                if other_ok:
                    break
    if other_ok:
        out.append(f"other arm ('{other_arm}') can reach this target ({other_pose_hint})")

    # Search steeper pitches first (helps low/table-close poses clear the table)
    for p in (75.0, 82.0, 88.0, 65.0):
        if p > pitch + 5.0 and ok(tuple(xyz), (p, yaw, roll)):
            out.append(f"pitch={p:.0f} at this position")
            break
    for p in (60.0, 45.0, 30.0, 15.0, 0.0):
        if p < pitch - 5.0 and ok(tuple(xyz), (p, yaw, roll)):
            out.append(f"pitch={p:.0f} at this position")
            break
    # Search nearby yaw offsets (e.g. box corners / angled edges where small yaw shift unlocks IK)
    yaw_found = False
    for dy in (-30.0, 30.0, -60.0, 60.0, 90.0, -90.0):
        y_try = ((yaw + dy + 180.0) % 360.0) - 180.0
        if ok(tuple(xyz), (pitch, y_try, roll)):
            out.append(f"yaw={y_try:.0f} at this position")
            yaw_found = True
            break
    if not yaw_found:
        for p_try in (75.0, 60.0, 45.0):
            for dy in (-45.0, 45.0, 90.0, -90.0):
                y_try = ((yaw + dy + 180.0) % 360.0) - 180.0
                if ok(tuple(xyz), (p_try, y_try, roll)):
                    out.append(f"pitch={p_try:.0f}, yaw={y_try:.0f} at this position")
                    yaw_found = True
                    break
            if yaw_found:
                break
    for dz in (-0.03, -0.06, -0.10, 0.03, 0.06):
        z = xyz[2] + dz
        if z > kin.TABLE_Z + 0.015 and ok((xyz[0], xyz[1], z), want):
            out.append(f"z={z:.3f} with this orientation")
            break
    # If this arm cannot reach the exact xy at any tested orientation/height, check a 3cm shift toward this arm's base
    if not any("at this position" in s or "with this orientation" in s for s in out):
        base_x = -0.25 if arm == "left" else 0.25
        base_y = -0.35
        vx, vy = base_x - float(xyz[0]), base_y - float(xyz[1])
        vnorm = math.hypot(vx, vy)
        if vnorm > 1e-3:
            ux, uy = vx / vnorm, vy / vnorm
            for shift_m in (0.03, 0.06):
                nx, ny = float(xyz[0]) + ux * shift_m, float(xyz[1]) + uy * shift_m
                if ok((nx, ny, float(xyz[2])), want):
                    out.append(f"nearby point ({nx:.3f}, {ny:.3f}, {float(xyz[2]):.3f}) shifted {int(shift_m*100)}cm toward '{arm}' base")
                    break
    # If the other arm can reach this target but this arm cannot, suggest a shared mid-table handoff point
    if other_ok and not any("at this position" in s for s in out):
        handoff_z = max(kin.TABLE_Z + 0.14, min(0.98, float(xyz[2]) + 0.08))
        for hx in (0.0, -0.05, 0.05):
            for hy in (-0.12, -0.18, -0.06):
                hp = (hx, hy, handoff_z)
                if ok_arm(arm, q, hp, (60.0, 0.0, 0.0)) and ok_arm(other_arm, other_q, hp, (60.0, 0.0, 0.0)):
                    out.append(f"shared handoff point ({hx:.2f}, {hy:.2f}, {handoff_z:.2f}) reachable by both arms")
                    break
            else:
                continue
            break
    return out, other_ok


def _followable(
    q: Sequence[float],
    ways: Sequence[Sequence[float]],
    *,
    step_rad: float = JOINT_STEP_RAD,
    final_step_rad: float | None = None,
) -> list[list[float]]:
    """Split joint waypoints into uniform steps bounded by ``step_rad`` per action."""

    out: list[list[float]] = []
    a = np.asarray(q, float)
    n_ways = len(ways)
    last_step = float(final_step_rad) if final_step_rad is not None else JOINT_STEP_RAD
    for idx, way in enumerate(ways):
        b = np.asarray(way, float)
        use_step = last_step if (idx == n_ways - 1 and n_ways > 1) else float(step_rad)
        n = max(1, math.ceil(float(np.max(np.abs(b - a))) / use_step))
        out.extend(list(a + (b - a) * (i / n)) for i in range(1, n + 1))
        a = b
    return out


def move_pose(
    primitives: Any,
    start_joints: dict[str, list[float]],
    xyz: Sequence[float],
    arm: str = "right",
    gripper: float = 0,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    path: str = "auto",
    speed: float = 1.0,
    stop_on_contact: bool = True,
) -> dict[str, Any]:
    """Move one arm's grasp point to ``xyz`` and an orientation: the tool behind ``move_to``.

    ``pitch`` / ``yaw`` / ``roll`` in degrees (:mod:`.robodojo_kinematics`); an angle left None
    keeps its current value, so a plain position move does not turn the wrist.  ``path``:
    ``"line"`` moves the grasp point along a straight line (each waypoint solved from the last),
    ``"joint"`` swings the joints straight to the solution, ``"auto"`` takes the line and falls
    back to the swing when the line cannot be followed.  Nothing moves when the exact target is
    out of reach or the motion would take the arm into the table: the result says why.
    """

    if arm not in ARMS:
        return {"error": "arm must be 'left' or 'right'"}
    if path not in ("auto", "line", "joint"):
        return {"error": "path must be 'auto', 'line' or 'joint'"}
    try:
        xyz = [float(v) for v in xyz]
    except (TypeError, ValueError):
        return {"error": "xyz must be three numbers"}
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        return {"error": "xyz must be three finite numbers"}
    grip = _command(gripper)
    state = _obs(primitives)["state"]
    q = _joints(state, arm)
    start = _tcp(arm, q)
    target, want = _target(arm, q, xyz, pitch, yaw, roll)
    ways, taken, first_why, note = _plan(
        arm, q, target, path, start_joints, speed=speed, stop_on_contact=stop_on_contact
    )
    result: dict[str, Any] = {
        "arm": arm,
        "target_xyz": [round(v, 4) for v in xyz],
        "target_angles": {
            "pitch": round(want[0], 1),
            "yaw": round(want[1], 1),
            "roll": round(want[2], 1),
        },
        "start_xyz": start,
        "steps_used": 0,
        "path": None,
    }
    if first_why is not None or not ways:
        other_arm_ok = False
        if first_why and (first_why.startswith("out of reach") or "into the table" in first_why):
            alts, other_arm_ok = _alternatives(arm, q, xyz, want, start_joints, state=state)
            first_why += (
                "; reachable instead: " + ", or ".join(alts)
                if alts
                else "; nothing close is reachable either: use the other arm or move the object"
            )
            result["other_arm_reachable"] = other_arm_ok
        now = _pose_summary(arm, q)
        result.update(
            final_xyz=now["xyz"],
            final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
            dist_to_target_m=round(float(np.linalg.norm(np.asarray(now["xyz"]) - xyz)), 4),
            orientation_error_deg=round(
                kin.rotation_error(kin.fk(arm, q)[:3, :3], target[:3, :3]), 1
            ),
            reached=False,
            ik_error=first_why or "ik failed",
        )
        return result
    goal = target
    result["path"] = taken
    if note:
        result["note"] = note
    steps = 0
    status: dict[str, Any] = {}
    prev_grip_cmd = _keep(primitives, state, arm)
    eff_grip = grip if grip is not None else prev_grip_cmd
    cur_width_m = kin.GRIPPER_MAX_SPAN_M * _opening(state, arm)
    was_holding = bool(
        prev_grip_cmd == 0.0
        and eff_grip == 0.0
        and cur_width_m > 2.0 * GRIP_MIN_GAP_M
    )
    dropped = False
    dropped_at_xyz: list[float] | None = None
    dropped_step: int | None = None
    stopped_early = False
    early_stop_q: Sequence[float] | None = None
    consec_lag = 0
    prev_act_tcp = np.asarray(kin.tcp(kin.fk(arm, q)), dtype=float)
    peak_speed_mps = 0.0
    for idx_w, way in enumerate(ways):
        primitives._check_cancelled()
        state, status = _act(primitives, state, {arm: way}, {arm: grip})
        steps += 1
        q_cur = _joints(state, arm)
        act_tcp = np.asarray(kin.tcp(kin.fk(arm, q_cur)), dtype=float)
        step_spd = float(np.linalg.norm(act_tcp - prev_act_tcp)) / ACTION_DT_S
        if step_spd > peak_speed_mps:
            peak_speed_mps = step_spd
        prev_act_tcp = act_tcp
        if _spent(status):
            break
        if was_holding and kin.GRIPPER_MAX_SPAN_M * _opening(state, arm) <= GRIP_MIN_GAP_M:
            dropped = True
            dropped_at_xyz = [round(float(v), 4) for v in act_tcp]
            dropped_step = steps
            early_stop_q = way
            break
        if stop_on_contact and idx_w < len(ways) - 1:
            cmd_tcp = np.asarray(kin.tcp(kin.fk(arm, way)), dtype=float)
            if float(np.linalg.norm(act_tcp - cmd_tcp)) > 0.015:
                # Check if actual progress along commanded step stalled (<30% of commanded step)
                prev_q_ref = ways[idx_w - 1] if idx_w > 0 else q
                prev_tcp = np.asarray(kin.tcp(kin.fk(arm, prev_q_ref)), dtype=float)
                step_vec = cmd_tcp - prev_tcp
                step_len = float(np.linalg.norm(step_vec))
                act_prog = float(np.dot(act_tcp - prev_tcp, step_vec) / step_len) if step_len > 1e-4 else 0.0
                if step_len <= 1e-4 or act_prog < 0.30 * step_len:
                    consec_lag += 1
                    if consec_lag >= 2:
                        stopped_early = True
                        early_stop_q = way
                        break
                else:
                    consec_lag = 0
            else:
                consec_lag = 0
    final_q = ways[-1]
    if not stopped_early and not dropped:
        prev_settle_q = _joints(state, arm)
        for settle_i in range(MAX_SETTLE_ACTIONS):
            if _spent(status):
                break
            err = max(abs(a - b) for a, b in zip(prev_settle_q, final_q, strict=True))
            if err < SETTLE_ERR_RAD:
                break
            primitives._check_cancelled()
            state, status = _act(primitives, state, {arm: final_q}, {arm: grip})
            steps += 1
            q_cur = _joints(state, arm)
            act_tcp = np.asarray(kin.tcp(kin.fk(arm, q_cur)), dtype=float)
            step_spd = float(np.linalg.norm(act_tcp - prev_act_tcp)) / ACTION_DT_S
            if step_spd > peak_speed_mps:
                peak_speed_mps = step_spd
            prev_act_tcp = act_tcp
            if was_holding and kin.GRIPPER_MAX_SPAN_M * _opening(state, arm) <= GRIP_MIN_GAP_M:
                dropped = True
                dropped_at_xyz = [round(float(v), 4) for v in act_tcp]
                dropped_step = steps
                break
            dq_step = max(abs(a - b) for a, b in zip(q_cur, prev_settle_q, strict=True))
            prev_settle_q = q_cur
            if settle_i >= 1 and dq_step < SETTLE_STILL_RAD:
                break
    q_now = _joints(state, arm)
    now = _pose_summary(arm, q_now)
    dist = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(arm, q_now))) - np.asarray(xyz)))
    turn = kin.rotation_error(kin.fk(arm, q_now)[:3, :3], goal[:3, :3])
    result.update(
        final_xyz=now["xyz"],
        final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
        dist_to_target_m=round(dist, 4),
        orientation_error_deg=round(turn, 1),
        reached=bool(dist <= ARRIVE_M and turn <= ARRIVE_DEG),
        steps_used=steps,
        peak_speed_mps=round(peak_speed_mps, 3),
        ik_error=None,
    )
    if dropped:
        result["dropped"] = True
        if dropped_at_xyz is not None:
            result["dropped_at_xyz"] = dropped_at_xyz
        if dropped_step is not None:
            result["dropped_step"] = dropped_step
        drop_note = "held object slipped/dropped during move (gripper closed to 0)"
        result["note"] = f"{result['note']}; {drop_note}" if result.get("note") else drop_note
    if stopped_early:
        result["stopped_early"] = True
    ref_q = early_stop_q if early_stop_q is not None else final_q
    planned = np.asarray(kin.tcp(kin.fk(arm, ref_q)), dtype=float)
    actual = np.asarray(kin.tcp(kin.fk(arm, q_now)), dtype=float)
    lag_vec = actual - planned
    lag_m = float(np.linalg.norm(lag_vec))
    dx_mm, dy_mm, dz_mm = (float(v) * 1000.0 for v in lag_vec)
    result["lag_mm"] = [round(dx_mm, 1), round(dy_mm, 1), round(dz_mm, 1)]
    if (stopped_early or lag_m > ARRIVE_M) and not _spent(status):
        prefix = "stopped early on contact" if stopped_early else f"the arm stopped {lag_m * 1000.0:.0f}mm short"
        result["blocked"] = (
            f"{prefix} "
            f"(dx={dx_mm:+.0f}, dy={dy_mm:+.0f}, dz={dz_mm:+.0f} mm): something is in the way"
        )
    return result


def move_both_pose(
    primitives: Any,
    start_joints: dict[str, list[float]],
    left_xyz: Sequence[float] | None = None,
    right_xyz: Sequence[float] | None = None,
    left_gripper: float = 0,
    right_gripper: float = 0,
    left_pitch: float | None = None,
    left_yaw: float | None = None,
    left_roll: float | None = None,
    right_pitch: float | None = None,
    right_yaw: float | None = None,
    right_roll: float | None = None,
    path: str = "auto",
) -> dict[str, Any]:
    """Plan both arms independently and step them simultaneously in one synchronized native action sequence."""
    if path not in ("auto", "line", "joint"):
        return {"error": "path must be 'auto', 'line' or 'joint'"}
    if left_xyz is None and right_xyz is None:
        return {"error": "at least one of left_xyz or right_xyz must be provided"}

    state = _obs(primitives)["state"]
    req = {
        "left": (left_xyz, _command(left_gripper), left_pitch, left_yaw, left_roll),
        "right": (right_xyz, _command(right_gripper), right_pitch, right_yaw, right_roll),
    }

    plans: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    for arm in ARMS:
        xyz_raw, g_cmd, p, y, r = req[arm]
        if xyz_raw is None:
            continue
        try:
            xyz = [float(v) for v in xyz_raw]
        except (TypeError, ValueError):
            errors[arm] = f"{arm}_xyz must be three numbers"
            continue
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            errors[arm] = f"{arm}_xyz must be three finite numbers"
            continue
        q = _joints(state, arm)
        target, want = _target(arm, q, xyz, p, y, r)
        ways, taken, first_why, note = _plan(arm, q, target, path, start_joints)
        if first_why is not None or not ways:
            errors[arm] = first_why or "ik failed"
            continue
        plans[arm] = {
            "xyz": xyz,
            "grip": g_cmd,
            "ways": ways,
            "taken": taken,
            "goal": target,
            "note": note,
            "start_xyz": _tcp(arm, q),
        }

    if not plans:
        return {"reached": False, "steps_used": 0, "ik_errors": errors}

    max_len = max(len(pl["ways"]) for pl in plans.values())
    steps = 0
    status: dict[str, Any] = {}
    was_holding_b = {
        arm: bool(
            _keep(primitives, state, arm) == 0.0
            and (pl["grip"] if pl["grip"] is not None else _keep(primitives, state, arm)) == 0.0
            and kin.GRIPPER_MAX_SPAN_M * _opening(state, arm) > 2.0 * GRIP_MIN_GAP_M
        )
        for arm, pl in plans.items()
    }
    consec_lag_b = {arm: 0 for arm in plans}
    dropped_b: set[str] = set()
    dropped_at_b: dict[str, list[float]] = {}
    dropped_step_b: dict[str, int] = {}
    stopped_early_b: set[str] = set()
    frozen_q_b: dict[str, Sequence[float]] = {}
    ref_cmds_b: dict[str, Sequence[float]] = {arm: pl["ways"][-1] for arm, pl in plans.items()}
    for idx in range(max_len):
        primitives._check_cancelled()
        joints_cmd = {
            arm: (frozen_q_b[arm] if arm in frozen_q_b else pl["ways"][min(idx, len(pl["ways"]) - 1)])
            for arm, pl in plans.items()
        }
        grips_cmd = {arm: pl["grip"] for arm, pl in plans.items()}
        state, status = _act(primitives, state, joints_cmd, grips_cmd)
        steps += 1
        if _spent(status):
            break
        for arm in plans:
            if arm in frozen_q_b:
                continue
            q_cur = _joints(state, arm)
            act_tcp = np.asarray(kin.tcp(kin.fk(arm, q_cur)), dtype=float)
            if was_holding_b[arm] and kin.GRIPPER_MAX_SPAN_M * _opening(state, arm) <= GRIP_MIN_GAP_M:
                dropped_b.add(arm)
                dropped_at_b[arm] = [round(float(v), 4) for v in act_tcp]
                dropped_step_b[arm] = steps
                ref_cmds_b[arm] = joints_cmd[arm]
                frozen_q_b[arm] = q_cur
            elif idx < len(plans[arm]["ways"]) - 1:
                cmd_tcp = np.asarray(kin.tcp(kin.fk(arm, joints_cmd[arm])), dtype=float)
                if float(np.linalg.norm(act_tcp - cmd_tcp)) > 0.015:
                    prev_q_ref = plans[arm]["ways"][idx - 1] if idx > 0 else q_cur
                    prev_tcp = np.asarray(kin.tcp(kin.fk(arm, prev_q_ref)), dtype=float)
                    step_vec = cmd_tcp - prev_tcp
                    step_len = float(np.linalg.norm(step_vec))
                    act_prog = float(np.dot(act_tcp - prev_tcp, step_vec) / step_len) if step_len > 1e-4 else 0.0
                    if step_len <= 1e-4 or act_prog < 0.30 * step_len:
                        consec_lag_b[arm] += 1
                        if consec_lag_b[arm] >= 2:
                            stopped_early_b.add(arm)
                            ref_cmds_b[arm] = joints_cmd[arm]
                            frozen_q_b[arm] = q_cur
                    else:
                        consec_lag_b[arm] = 0
                else:
                    consec_lag_b[arm] = 0
        # Stop the whole loop once all active arms are frozen
        if len(frozen_q_b) == len(plans):
            break

    final_cmds = {
        arm: (frozen_q_b[arm] if arm in frozen_q_b else pl["ways"][-1])
        for arm, pl in plans.items()
    }
    grips_cmd = {arm: pl["grip"] for arm, pl in plans.items()}
    active_settle_arms = [arm for arm in plans if arm not in frozen_q_b]
    if active_settle_arms:
        prev_q_b = {arm: _joints(state, arm) for arm in active_settle_arms}
        for settle_i in range(MAX_SETTLE_ACTIONS):
            if _spent(status):
                break
            if all(
                max(abs(a - b) for a, b in zip(prev_q_b[arm], final_cmds[arm], strict=True)) < SETTLE_ERR_RAD
                for arm in active_settle_arms
            ):
                break
            primitives._check_cancelled()
            state, status = _act(primitives, state, final_cmds, grips_cmd)
            steps += 1
            still_all = True
            for arm in active_settle_arms:
                q_cur = _joints(state, arm)
                if max(abs(a - b) for a, b in zip(q_cur, prev_q_b[arm], strict=True)) >= SETTLE_STILL_RAD:
                    still_all = False
                prev_q_b[arm] = q_cur
                if was_holding_b[arm] and kin.GRIPPER_MAX_SPAN_M * _opening(state, arm) <= GRIP_MIN_GAP_M:
                    dropped_b.add(arm)
                    dropped_at_b[arm] = [round(float(v), 4) for v in kin.tcp(kin.fk(arm, q_cur))]
                    dropped_step_b[arm] = steps
            if any(arm in dropped_b for arm in active_settle_arms) or (settle_i >= 1 and still_all):
                break

    out: dict[str, Any] = {"steps_used": steps}
    all_reached = not bool(errors)
    for arm, pl in plans.items():
        q_now = _joints(state, arm)
        now = _pose_summary(arm, q_now)
        dist = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(arm, q_now))) - np.asarray(pl["xyz"])))
        turn = kin.rotation_error(kin.fk(arm, q_now)[:3, :3], pl["goal"][:3, :3])
        reached = bool(dist <= ARRIVE_M and turn <= ARRIVE_DEG)
        all_reached = all_reached and reached
        planned = np.asarray(kin.tcp(kin.fk(arm, ref_cmds_b[arm])), dtype=float)
        actual = np.asarray(kin.tcp(kin.fk(arm, q_now)), dtype=float)
        lag_vec = actual - planned
        lag_m = float(np.linalg.norm(lag_vec))
        is_blocked = bool((arm in stopped_early_b or lag_m > ARRIVE_M) and not _spent(status))
        arm_out = {
            "final_xyz": now["xyz"],
            "dist_to_target_m": round(dist, 4),
            "orientation_error_deg": round(turn, 1),
            "reached": reached,
            "path": pl["taken"],
            "blocked": is_blocked,
            "lag_mm": [round(float(v) * 1000.0, 1) for v in lag_vec],
        }
        if arm in stopped_early_b:
            arm_out["stopped_early"] = True
        if arm in dropped_b:
            arm_out["dropped"] = True
            if arm in dropped_at_b:
                arm_out["dropped_at_xyz"] = dropped_at_b[arm]
            if arm in dropped_step_b:
                arm_out["dropped_step"] = dropped_step_b[arm]
        out[arm] = arm_out
    if errors:
        out["ik_errors"] = errors
    out["reached"] = all_reached
    return out



def grip(
    primitives: Any, arm: str = "right", gripper: float = 1, opening: float | None = None
) -> dict[str, Any]:
    """Close (1) or open (-1) one gripper: repeat the command until the fingers stop.

    ``opening`` (0..1, with an open command only) opens to that reading instead of all the
    way, e.g. to reach between close neighbours.
    """

    if arm not in ARMS:
        return {"error": "arm must be 'left' or 'right'"}
    command = _command(gripper)
    if command is None:
        return {"error": "gripper must be 1 (close) or -1 (open)"}
    if opening is not None:
        try:
            opening = float(opening)
        except (TypeError, ValueError):
            return {"error": "opening must be a number between 0 and 1"}
        if command < 0.5 or not 0.0 < opening <= 1.0:
            return {"error": "opening is for an open command, between 0 (excluded) and 1"}
        command = opening
    state = _obs(primitives)["state"]
    hold = {a: _joints(state, a) for a in ARMS}  # both arms keep the joints they had
    prev_cmd = _keep(primitives, state, arm)
    before = _opening(state, arm)
    steps = 0
    status: dict[str, Any] = {}
    last = before
    for _ in range(GRIP_MAX_ACTIONS):
        primitives._check_cancelled()
        state, status = _act(primitives, state, hold, {arm: command})
        steps += 1
        now = _opening(state, arm)
        if steps >= 2 and abs(now - last) < GRIP_STILL:
            break
        last = now
        if _spent(status):
            break
    measured = _opening(state, arm)
    closing = command == 0.0
    width = kin.GRIPPER_MAX_SPAN_M * max(0.0, measured)
    holding = bool(closing and width > GRIP_MIN_GAP_M)
    out_grip: dict[str, Any] = {
        "arm": arm,
        "gripper": "closed" if closing else "open",
        "opening": round(measured, 4),
        "opening_before": round(before, 4),
        "holding": holding,
        "width_m": round(width, 4) if closing else None,
        "steps_used": steps,
        "status": {k: status[k] for k in ("step",) if k in status},
    }
    return out_grip


def home(
    primitives: Any,
    start_joints: dict[str, list[float]],
    arm: str = "both",
    tol: float = HOME_TOL_RAD,
    max_steps: int = HOME_MAX_ACTIONS,
    lift: bool = False,
) -> dict[str, Any]:
    """Drive one arm or both smoothly back to ``start_joints`` via joint-space interpolation.

    Holds any unnamed arm steady and preserves gripper openings. No implicit vertical lift or
    tuck heuristic is injected; callers needing obstacle clearance should lift explicitly first.
    """
    del lift
    if arm not in (*ARMS, "both"):
        return {"error": "arm must be 'left', 'right' or 'both'"}
    arms = ARMS if arm == "both" else (arm,)

    def error_of(state: dict[str, Any]) -> float:
        gaps = [0.0]
        for name in arms:
            gaps += [
                abs(a - b) for a, b in zip(_joints(state, name), start_joints[name], strict=True)
            ]
        return max(gaps)

    def _home_target(q_cur: np.ndarray, q_start: Sequence[float]) -> np.ndarray:
        """Choose the nearest equivalent joint target within physical limits (handles +/-2pi wrap)."""
        tgt = np.asarray(q_start, dtype=float).copy()
        for idx, (lo, hi) in enumerate(kin.JOINT_LIMITS):
            diff = float(tgt[idx] - q_cur[idx])
            if abs(diff) > math.pi:
                for shift in (-2.0 * math.pi, 2.0 * math.pi):
                    cand = float(tgt[idx]) + shift
                    if lo <= cand <= hi and abs(cand - float(q_cur[idx])) < abs(diff):
                        tgt[idx] = cand
                        break
        return tgt

    state = _obs(primitives)["state"]
    error = error_of(state)
    steps_used = 0
    status: dict[str, Any] = {}
    swing = 0
    while error > tol and swing < max_steps and not _spent(status):
        primitives._check_cancelled()
        cmds: dict[str, list[float]] = {}
        for name in arms:
            q_cur = np.asarray(_joints(state, name), dtype=float)
            q_tgt = _home_target(q_cur, start_joints[name])
            delta = q_tgt - q_cur
            max_d = float(np.max(np.abs(delta)))
            if max_d > JOINT_STEP_RAD:
                cmds[name] = (q_cur + delta * (JOINT_STEP_RAD / max_d)).tolist()
            else:
                cmds[name] = q_tgt.tolist()
        state, status = _act(primitives, state, cmds, {})
        steps_used += 1
        swing += 1
        error = error_of(state)
    return {
        "arm": arm,
        "reached": error <= tol,
        "max_joint_error_rad": round(error, 4),
        "steps_used": steps_used,
    }


# ---------------------------------------------------------------------------
# perception
# ---------------------------------------------------------------------------


def _on_robot(state: dict[str, Any], points: np.ndarray, radius: float = 0.045) -> np.ndarray:
    """Which world points lie on either arm's public URDF link chain or STL gripper bounding boxes."""

    hit = np.zeros(len(points), dtype=bool)
    if len(points) == 0:
        return hit

    def near(a: np.ndarray, b: np.ndarray, within: float) -> np.ndarray:
        ab = b - a
        n = float(ab @ ab)
        t = np.clip(((points - a) @ ab) / n, 0.0, 1.0) if n > 1e-12 else np.zeros(len(points))
        return np.linalg.norm(points - (a + t[:, None] * ab), axis=1) < within

    def in_box(local: np.ndarray, xb: tuple[float, float], yb: tuple[float, float], zb: tuple[float, float], pad: float = 0.01) -> np.ndarray:
        return (
            (local[:, 0] >= xb[0] - pad)
            & (local[:, 0] <= xb[1] + pad)
            & (local[:, 1] >= yb[0] - pad)
            & (local[:, 1] <= yb[1] + pad)
            & (local[:, 2] >= zb[0] - pad)
            & (local[:, 2] <= zb[1] + pad)
        )

    y_in0, y_out0 = kin.GRIPPER_FINGER_Y_CLOSED_BOUNDS
    for arm in ARMS:
        try:
            q = _joints(state, arm)
        except (KeyError, TypeError, ValueError):
            continue
        if len(q) != 6:
            continue
        fr = kin.frames(arm, q)
        chain = [f[:3, 3] for f in fr]
        for a, b in zip(chain, chain[1:], strict=False):
            hit |= near(a, b, radius)
        origin, rot = fr[-1][:3, 3], fr[-1][:3, :3]
        local = (points - origin) @ rot
        hit |= in_box(
            local,
            kin.GRIPPER_LINK6_X_BOUNDS,
            (-kin.GRIPPER_LINK6_Y_HALF, kin.GRIPPER_LINK6_Y_HALF),
            (-kin.GRIPPER_LINK6_Z_HALF, kin.GRIPPER_LINK6_Z_HALF),
        )
        opening = min(max(_opening(state, arm), 0.0), 1.0)
        shift = kin.GRIPPER_JOINT_UPPER_M * opening
        for sign in (1.0, -1.0):
            yb = (min(sign * (y_in0 + shift), sign * (y_out0 + shift)), max(sign * (y_in0 + shift), sign * (y_out0 + shift)))
            hit |= in_box(local, kin.GRIPPER_FINGER_X_BOUNDS, yb, kin.GRIPPER_FINGER_Z_BOUNDS)
    return hit


def _camera(obs: dict[str, Any], camera: str) -> dict[str, Any] | None:
    return (obs.get("vision") or {}).get(camera)


def depth_image(cam: dict[str, Any]) -> np.ndarray | None:
    """A camera's depth along its optical axis, metres (H x W), or None when it has none.

    Supports ``depth`` (float metres), ``distance_to_image_plane``, or
    ``approximate_depth`` (millimetres) when present in the camera dictionary.
    """

    for key, scale in (
        ("distance_to_image_plane", 1.0),
        ("depth", 1.0),
        ("approximate_depth", 1e-3),
    ):
        raw = cam.get(key)
        if raw is None:
            continue
        depth = np.asarray(raw)
        scale = 1e-3 if depth.dtype.kind in "iu" else scale  # integers are millimetres
        depth = depth.astype(np.float64) * scale
        return depth[..., 0] if depth.ndim == 3 else depth
    return None


def extrinsic_of(cam: dict[str, Any]) -> Any:
    """A camera's pose in the world (4 x 4): RoboDojo names it ``extrinsic_matrix``,
    XPolicyLab's observation format ``extrinsics_matrix``."""

    pose = cam.get("extrinsic_matrix")
    return cam.get("extrinsics_matrix") if pose is None else pose


def world_points(
    cam: dict[str, Any], rows: np.ndarray, cols: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """World points of pixels through the depth image, and which pixels had a valid depth.

    Isaac cameras look along -Z and the depth (``distance_to_image_plane``) is
    measured along the optical axis.
    """

    depth = depth_image(cam)
    if depth is None:
        raise KeyError("no depth image in the observation")
    k = np.asarray(cam["intrinsic_matrix"], dtype=np.float64)
    t = np.asarray(extrinsic_of(cam), dtype=np.float64)
    d = depth[rows, cols]
    valid = np.isfinite(d) & (d > 0)
    r, c, d = rows[valid], cols[valid], d[valid]
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    p = np.stack([(c - cx) / fx * d, -(r - cy) / fy * d, -d, np.ones_like(d)])
    return (t @ p)[:3].T, valid


def _cells(xy: np.ndarray, cell: float = FOOTPRINT_CELL_M) -> np.ndarray:
    """One point per occupied grid cell (the mean of the points in it): the footprint with
    the same weight everywhere."""

    _, cell_of, count = np.unique(
        np.floor(xy / cell).astype(np.int64), axis=0, return_inverse=True, return_counts=True
    )
    cell_of = cell_of.reshape(-1)
    sums = np.stack([np.bincount(cell_of, weights=xy[:, i]) for i in (0, 1)], axis=1)
    return sums / count[:, None]


def _footprint(xy: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """A footprint's rectangle: the heading of its long side (degrees from +x, -90 .. 90), its
    length and width, and its centre.

    Every occupied cell counts once, so the answer does not depend on how densely each part
    of the object was seen.  An elongated footprint lies along its principal axes; a nearly
    isotropic (square or circular) footprint uses the minimum-area bounding rectangle over
    all headings.
    """

    cells = _cells(xy)
    trim = [FOOTPRINT_TRIM, 100.0 - FOOTPRINT_TRIM]

    def extents(deg: float) -> tuple[float, float, float, float, float, np.ndarray, np.ndarray]:
        a = math.radians(deg)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        (ul, uh), (vl, vh) = np.percentile(cells @ u, trim), np.percentile(cells @ v, trim)
        return float((uh - ul) * (vh - vl)), ul, uh, vl, vh, u, v

    spread, axes = np.linalg.eigh(np.cov((cells - cells.mean(axis=0)).T))
    if spread[1] >= LONG_FOOTPRINT * max(float(spread[0]), 1e-12):
        heading = math.degrees(math.atan2(axes[1, 1], axes[0, 1]))
    else:
        coarse = min(np.arange(0.0, 90.0, 2.0), key=lambda d: extents(d)[0])
        heading = min(np.arange(coarse - 2.0, coarse + 2.01, 0.25), key=lambda d: extents(d)[0])
    _, ul, uh, vl, vh, u, v = extents(heading)
    centre = u * (ul + uh) / 2 + v * (vl + vh) / 2
    length, width = uh - ul, vh - vl
    if width > length:
        length, width, heading = width, length, heading + 90.0
    return (heading + 90.0) % 180.0 - 90.0, float(length), float(width), centre


def object_geometry(points: np.ndarray) -> dict[str, Any] | None:
    """Extent, heading and heights of an object from its visible surface points (N x 3).

    Supports both 3D point clouds (depth or multi-view triangulation) and single-view
    table-plane projections (``z == TABLE_Z``).
    """

    pts_arr = np.asarray(points, dtype=np.float64)
    if pts_arr.ndim != 2 or pts_arr.shape[1] != 3 or len(pts_arr) == 0:
        return None
    above = pts_arr[pts_arr[:, 2] > kin.TABLE_Z + 0.004]
    if len(above) >= 12:
        pts = above
    else:
        on_or_above = pts_arr[pts_arr[:, 2] >= kin.TABLE_Z - 1e-4]
        if len(on_or_above) < 12:
            return None
        pts = on_or_above
    med = np.median(pts[:, :2], axis=0)
    spread = np.median(np.linalg.norm(pts[:, :2] - med, axis=1))
    keep = np.linalg.norm(pts[:, :2] - med, axis=1) <= max(4.0 * spread, 0.03)
    pts = pts[keep]  # drop distant edge outliers
    if len(pts) < 4:
        return None
    top = max(kin.TABLE_Z, float(np.percentile(pts[:, 2], 97)))
    heading, length, width, mid = _footprint(pts[:, :2])
    across_heading = (heading + 180.0) % 180.0 - 90.0
    return {
        "center_xyz": [
            round(float(mid[0]), 4),
            round(float(mid[1]), 4),
            round((top + kin.TABLE_Z) / 2, 4),
        ],
        "top_z": round(top, 4),
        "height_m": round(max(0.0, top - kin.TABLE_Z), 4),
        "length_m": round(length, 4),
        "width_m": round(width, 4),
        "long_axis_deg": round(heading, 1),
        # pointing straight down, this yaw closes the fingers across the narrow side
        "grasp_yaw": round(across_heading, 1),
        "points": int(len(pts)),
    }


# ---------------------------------------------------------------------------
# perception without a depth image (RoboDojo's evaluation client sends none by default)
# ---------------------------------------------------------------------------

_WRISTS = {"cam_left_wrist": "left", "cam_right_wrist": "right"}


def colour_only(primitives: Any, cam: dict[str, Any] | None = None) -> bool:
    """Whether perception works from colour images alone.

    Always when the host says so (``primitives.colour_only``, which the host for RoboDojo's
    own evaluation client sets), and whenever the observation simply carries no depth image.
    """

    if getattr(primitives, "colour_only", False):
        return True
    if cam is None:
        return False
    return depth_image(cam) is None


def _shown(obs: dict[str, Any]) -> dict[str, Any]:
    """Return the robot state aligned with the camera images.

    Images and joint readings may arrive at different times. Use a nonempty
    ``image_state`` supplied by the observation bridge for camera geometry.
    Otherwise use the current public ``state``, or an empty mapping if absent.
    """

    shown = obs.get("image_state")
    return shown if isinstance(shown, dict) and shown else (obs.get("state") or {})


def _view(camera: str, state: dict[str, Any]) -> sight.View | None:
    """A camera's pose from the state alone: the head camera is fixed, a wrist camera rides on
    its arm's end-effector link."""

    if camera == "cam_head":
        return sight.head_view()
    arm = _WRISTS.get(camera)
    pose = state.get(f"{arm}_ee_pose") if arm else None
    if pose is None:
        return None
    return sight.wrist_view([float(v) for v in np.ravel(pose)[:7]])


def _scene(primitives: Any, obs: dict[str, Any]) -> dict[str, Any]:
    """What has been measured in the images of this observation (kept until they change)."""

    marks = []
    for name in sorted(obs.get("vision") or {}):
        color = (obs["vision"][name] or {}).get("color")
        if color is not None:
            marks.append(zlib.crc32(np.ascontiguousarray(np.asarray(color)[::8, ::8]).tobytes()))
    key = tuple(marks)
    scene = getattr(primitives, "_scene", None)
    if not isinstance(scene, dict) or scene.get("key") != key:
        scene = {"key": key, "regions": []}
        try:
            primitives._scene = scene
        except AttributeError:
            pass
    return scene


def _behind_robot(mask: np.ndarray, outline: np.ndarray) -> bool:
    """Whether the robot's outline runs along the mask's edge: it then hides part of the object."""

    grown = mask.copy()
    for _ in range(RIM_PX):
        wider = grown.copy()
        wider[1:] |= grown[:-1]
        wider[:-1] |= grown[1:]
        wider[:, 1:] |= grown[:, :-1]
        wider[:, :-1] |= grown[:, 1:]
        grown = wider
    rim = grown & ~mask
    return bool(rim.any()) and float(outline[rim].mean()) >= HIDDEN_RIM_SHARE


def _measure_in_colour(
    primitives: Any,
    obs: dict[str, Any],
    camera: str,
    mask: np.ndarray,
    text_prompt: str | None,
    min_score: float,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """An object's geometry from its mask in ``camera`` and whatever the other cameras show of it.

    The other cameras are asked for the object twice: by the same words, and by the pixels
    where points of the first mask's rays fall in their image (:func:`.robodojo_sight.seeds`);
    :func:`.robodojo_sight.measure` takes of those masks the one that is the same object.
    Returns the geometry (``object_geometry`` of the surface points) and what was seen.
    """

    state = _shown(obs)
    vision = obs.get("vision") or {}
    seen: dict[str, Any] = {"views": 1}
    view = _view(camera, state)
    if view is None:
        return None, seen
    first = sight.Sight(view, mask)
    sam3 = getattr(primitives, "sam3_client", None)
    others = []
    spots = sight.seeds(first)
    for name in vision:
        if name == camera or sam3 is None:
            continue
        other = _view(name, state)
        color = (vision[name] or {}).get("color")
        if other is None or color is None:
            continue
        robot = sight.robot_pixels(other, state, own=_WRISTS.get(name))
        masks = []
        if text_prompt:
            try:
                res = sam3.segment(color, text_prompt=text_prompt, min_score=min_score)
                if res.found:
                    masks.append(np.asarray(res.mask, dtype=bool))
            except Exception:
                pass
        tried: list[tuple[int, int]] = []
        if len(spots):
            r, c, depth = other.project(spots)
            for ri, ci, di in zip(r, c, depth, strict=True):
                at = (int(round(float(ri))), int(round(float(ci))))
                inside = 0 <= at[0] < other.shape[0] and 0 <= at[1] < other.shape[1]
                if di <= 0.02 or not inside or robot[at]:
                    continue
                if any(abs(at[0] - a) + abs(at[1] - b) < SEED_APART_PX for a, b in tried):
                    continue
                if any(m[at] for m in masks):
                    continue  # the mask there is already a candidate
                tried.append(at)
                try:
                    res = sam3.segment(color, point=[at[0], at[1]], min_score=min_score)
                    if res.found:
                        masks.append(np.asarray(res.mask, dtype=bool))
                except Exception:
                    pass
        if masks:
            others.append([sight.Sight(other, m, robot) for m in masks])
    res = sight.measure(first, others)
    if res is None:
        return None, seen
    seen["views"] = int(res["views"])
    if res["views"] == 1:
        outline = sight.robot_pixels(view, state, own=_WRISTS.get(camera), scale=1.0, between=False)
        if _behind_robot(np.asarray(mask, dtype=bool), outline):
            seen["guess"] = (
                "one camera sees it and the robot's arm is in front of part of it: projected onto "
                "table plane (move the arm away or position a wrist camera over it for 3D height)"
            )
        else:
            seen["guess"] = (
                "one camera sees it: projected onto table plane (position a wrist camera over it "
                "for two-view 3D height)"
            )
    points = np.asarray(res["points"], dtype=np.float64)
    _scene(primitives, obs)["regions"].append(
        {"camera": camera, "rows": res["rows"], "cols": res["cols"], "points": points}
    )
    return object_geometry(points), seen


def probe(primitives: Any, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
    """The world point a pixel shows, without a depth image.

    The object under the pixel is segmented from that pixel and measured as ``locate`` measures
    one; the answer is where the pixel's ray meets it.  A pixel on nothing that stands out
    (the table, or something too flat to measure) is where its ray meets the table.
    """

    obs = _obs(primitives)
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    color = cam.get("color")
    if color is None:
        return {"error": "camera color image missing"}
    state = _shown(obs)
    view = _view(camera, state)
    if view is None:
        return {"error": f"no pose for camera {camera!r} in the state"}
    row, col = int(row), int(col)
    if not (0 <= row < view.shape[0] and 0 <= col < view.shape[1]):
        return {
            "error": f"pixel [{row}, {col}] is outside the {view.shape[0]} x {view.shape[1]} image"
        }

    def answer(xyz: np.ndarray, surface: str) -> dict[str, Any]:
        depth = float(-((xyz - view.pos) @ view.rot)[2])
        return {
            "camera": camera,
            "pixel": [row, col],
            "world_xyz": [round(float(v), 4) for v in xyz],
            "depth_m": round(depth, 4),
            "surface": surface,
        }

    def on_table() -> dict[str, Any]:
        xy, ok = view.on_plane(np.array([row]), np.array([col]), kin.TABLE_Z)
        x, y = float(xy[0, 0]), float(xy[0, 1])
        on = kin.TABLE_X[0] - 0.01 <= x <= kin.TABLE_X[1] + 0.01
        on = on and kin.TABLE_Y[0] - 0.01 <= y <= kin.TABLE_Y[1] + 0.01
        if not ok[0] or not on:
            return {"error": "the pixel looks past the table: there is no depth image to say where"}
        return answer(np.array([x, y, kin.TABLE_Z]), "table")

    def in_region(region: dict[str, Any]) -> dict[str, Any] | None:
        if region["camera"] != camera or len(region["rows"]) == 0:
            return None
        gap = (region["rows"] - row) ** 2 + (region["cols"] - col) ** 2
        i = int(np.argmin(gap))
        if gap[i] > PROBE_REACH_PX**2:
            return None
        if gap[i] == 0:
            return answer(region["points"][i], "object")
        # between measured pixels: this pixel's own ray, as far out as its neighbour's point
        d = view.rays(np.array([row]), np.array([col]))[0]
        depth = float(-((region["points"][i] - view.pos) @ view.rot)[2])
        return answer(view.pos + d * depth, "object")

    scene = _scene(primitives, obs)
    for region in scene["regions"]:
        hit = in_region(region)
        if hit is not None:
            return hit
    for flat in scene.get("flat", ()):
        if flat["camera"] == camera and flat["mask"][row, col]:
            return on_table()
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return on_table()
    try:
        res = sam3.segment(color, point=[row, col], min_score=0.0)
        mask = np.asarray(res.mask, dtype=bool) if res.found else None
    except Exception:
        mask = None
    if mask is None or not mask[row, col] or mask.sum() > PROBE_TABLE_SHARE * mask.size:
        if mask is not None and mask[row, col]:
            scene.setdefault("flat", []).append({"camera": camera, "mask": mask})
        return on_table()
    n_regions_before = len(scene["regions"])
    geo, _seen = _measure_in_colour(primitives, obs, camera, mask, None, 0.0)
    if geo is not None and len(scene["regions"]) > n_regions_before:
        hit = in_region(scene["regions"][-1])
        if hit is not None:
            return hit
    scene.setdefault("flat", []).append({"camera": camera, "mask": mask})
    return on_table()


probe._readonly = True  # type: ignore[attr-defined]


def back_project(primitives: Any, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
    """The world point a pixel shows: through the depth image where there is one.

    Projects through depth when available; otherwise delegates to :func:`probe`.
    """

    obs = _obs(primitives)
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    if colour_only(primitives, cam):
        return probe(primitives, row, col, camera)
    depth = depth_image(cam)
    k = np.asarray(cam.get("intrinsic_matrix"), dtype=np.float64)
    t = np.asarray(extrinsic_of(cam), dtype=np.float64)
    if k.shape != (3, 3) or t.shape != (4, 4):
        return {"error": f"calibration missing/invalid: K={k.shape} T={t.shape}"}
    h, w = int(depth.shape[0]), int(depth.shape[1])
    row, col = int(row), int(col)
    if not (0 <= row < h and 0 <= col < w):
        return {"error": f"pixel out of range: row 0..{h - 1}, col 0..{w - 1}"}
    d = float(depth[row, col])
    if not math.isfinite(d) or d <= 0:
        return {"error": f"invalid depth at pixel: {d}"}
    points, _valid = world_points(cam, np.array([row]), np.array([col]))
    return {
        "camera": camera,
        "pixel": [row, col],
        "depth_m": round(d, 4),
        "world_xyz": [round(float(v), 4) for v in points[0]],
    }


back_project._readonly = True  # type: ignore[attr-defined]


def locate(
    primitives: Any,
    text_prompt: str,
    camera: str = "cam_head",
    min_score: float = 0.2,
) -> dict[str, Any]:
    """Segment an object by text and measure it in 3D from the depth image."""

    if not isinstance(text_prompt, str) or not text_prompt.strip():
        return {"error": "text_prompt must be a non-empty string"}
    obs = _obs(primitives)
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    color = cam.get("color")
    if color is None:
        return {"error": "camera color image missing"}
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return {"error": "sam3_client not configured"}
    res = sam3.segment(color, text_prompt=text_prompt, min_score=float(min_score))
    if not res.found:
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    mask = np.asarray(res.mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    out: dict[str, Any] = {
        "camera": camera,
        "found": True,
        "text_prompt": text_prompt,
        "score": round(float(res.score), 3),
        "area_px": int(mask.sum()),
        "centroid_rc": [int(rows.mean()), int(cols.mean())] if len(rows) else None,
    }
    if colour_only(primitives, cam):
        view = _view(camera, _shown(obs))
        if view is not None:
            outline = sight.robot_pixels(
                view, _shown(obs), own=_WRISTS.get(camera), scale=1.0, between=False
            )
            share = float(outline[mask].mean()) if mask.any() else 0.0
            if share > 0:
                out["robot_px_fraction"] = round(share, 3)
            if share >= ROBOT_MASK_SHARE and float(res.score) < ROBOT_MASK_SCORE:
                out["views"] = 1
                out["geometry_error"] = "the mask lies on the robot's own arm or gripper"
                return out
        geo, seen = _measure_in_colour(primitives, obs, camera, mask, text_prompt, float(min_score))
        out["views"] = seen["views"]
        if seen.get("guess"):
            out["height_guess"] = seen["guess"]
        if geo is None:
            out["geometry_error"] = (
                seen.get("hidden") or "too little of it above the table (flat, far or hidden)"
            )
            return out
        x, y = float(geo["center_xyz"][0]), float(geo["center_xyz"][1])
        if not (
            kin.TABLE_X[0] - OFF_TABLE_M <= x <= kin.TABLE_X[1] + OFF_TABLE_M
            and kin.TABLE_Y[0] - OFF_TABLE_M <= y <= kin.TABLE_Y[1] + OFF_TABLE_M
        ):
            out["geometry_error"] = "what the mask shows is not on the table"
            return out
        out.update(geo)
        return out
    try:
        points, _valid = world_points(cam, rows, cols)
    except Exception as exc:  # noqa: BLE001 - a missing depth image is a result, not a crash
        out["geometry_error"] = f"no depth: {exc}"
        return out
    on_robot = _on_robot(_shown(obs), points)
    if on_robot.any():
        out["robot_px_fraction"] = round(float(on_robot.mean()), 3)
        points = points[~on_robot]
    geo = object_geometry(points)
    if geo is None:
        out["geometry_error"] = (
            "the mask lies on the robot's own arm or gripper"
            if out.get("robot_px_fraction", 0) > 0.5
            else "too few points above the table (flat, far or hidden)"
        )
        return out
    out.update(geo)
    return out


#: Read-only perception tool (changes nothing in the scene).
locate._readonly = True  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------

_ARM = {"type": "string", "enum": list(ARMS)}
SPECS: dict[str, dict[str, Any]] = {
    "move_pose": {
        "name": "move_pose",
        "description": "Move an arm's grasp point to a position and orientation (degrees) with "
        "the host's IK; angles left out keep their current value.",
        "input_schema": {
            "type": "object",
            "properties": {
                "xyz": {"type": "array", "items": {"type": "number"}},
                "arm": _ARM,
                "gripper": {"type": "number"},
                "pitch": {"type": "number"},
                "yaw": {"type": "number"},
                "roll": {"type": "number"},
                "path": {"type": "string", "enum": ["auto", "line", "joint"]},
            },
            "required": ["xyz"],
        },
    },
    "grip": {
        "name": "grip",
        "description": "Close (1) or open (-1) a gripper fully and report what it holds.",
        "input_schema": {
            "type": "object",
            "properties": {
                "arm": _ARM,
                "gripper": {"type": "number"},
                "opening": {"type": "number"},
            },
            "required": ["gripper"],
        },
    },
    "locate": {
        "name": "locate",
        "description": "Segment an object by text and measure its extent, heading and height.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text_prompt": {"type": "string"},
                "camera": {"type": "string"},
                "min_score": {"type": "number"},
            },
            "required": ["text_prompt"],
        },
    },
    "back_project": {
        "name": "back_project",
        "description": "The world point a pixel shows: on the object under it, else on the table.",
        "input_schema": {
            "type": "object",
            "properties": {
                "row": {"type": "integer"},
                "col": {"type": "integer"},
                "camera": {"type": "string"},
            },
            "required": ["row", "col"],
        },
    },
    "home": {
        "name": "home",
        "description": "Return one arm or both to the joint angles the episode started with; "
        "gripper openings are kept.",
        "input_schema": {
            "type": "object",
            "properties": {"arm": {"type": "string", "enum": [*ARMS, "both"]}},
            "required": [],
        },
    },
}


def register(toolkit: Any) -> None:
    """Add this module's tools to a freshly booted RoboDojo toolkit.

    The joint angles of ``home`` are read here at episode start.  Stateful
    handlers record a step after execution; ``locate`` is marked read-only.
    """

    primitives = toolkit._primitives
    state = primitives.env.get_obs().get("state", {})
    start = {arm: _joints(state, arm) for arm in ARMS}
    handlers = {
        "move_pose": partial(move_pose, primitives, start),
        "grip": partial(grip, primitives),
        "locate": partial(locate, primitives),
        "home": partial(home, primitives, start),
    }
    for name, handler in handlers.items():
        toolkit.add_tool(name, SPECS[name], handler)


__all__ = [
    "GRIP_MIN_GAP_M",
    "HOME_MAX_ACTIONS",
    "HOME_TOL_RAD",
    "SPECS",
    "back_project",
    "colour_only",
    "depth_image",
    "extrinsic_of",
    "grip",
    "home",
    "locate",
    "move_pose",
    "object_geometry",
    "probe",
    "register",
    "world_points",
]


def preview_pose(
    primitives: Any,
    start_joints: dict[str, list[float]],
    xyz: Sequence[float],
    arm: str = "right",
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    path: str = "auto",
) -> dict[str, Any]:
    """0-step IK and path-clearance pre-check for ``move_to`` (advances zero native steps)."""
    if arm not in ARMS:
        return {"reachable": False, "error": "arm must be 'left' or 'right'"}
    if path not in ("auto", "line", "joint"):
        return {"reachable": False, "error": "path must be 'auto', 'line' or 'joint'"}
    try:
        xyz = [float(v) for v in xyz]
    except (TypeError, ValueError):
        return {"reachable": False, "error": "xyz must be three numbers"}
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        return {"reachable": False, "error": "xyz must be three finite numbers"}
    state = _obs(primitives)["state"]
    q = _joints(state, arm)
    target, want = _target(arm, q, xyz, pitch, yaw, roll)
    ways, taken, err, note = _plan(arm, q, target, path, start_joints)
    if ways and err is None:
        return {
            "reachable": True,
            "arm": arm,
            "path": taken,
            "estimated_steps": len(ways),
            "note": note,
            "ik_error": None,
            "alternatives": [],
        }
    alts, other_arm_ok = _alternatives(arm, q, xyz, want, start_joints, state=state)
    return {
        "reachable": False,
        "arm": arm,
        "other_arm_reachable": other_arm_ok,
        "path": None,
        "estimated_steps": 0,
        "note": None,
        "ik_error": err or "unreachable",
        "alternatives": alts,
    }


preview_pose._readonly = True  # type: ignore[attr-defined]
