# SPDX-License-Identifier: Apache-2.0
# Compliance lineage and changes: docs/submission_compliance.md.
"""Inverse kinematics and uniform-speed path generation for one ARX X5 arm.

Solver: Levenberg-Marquardt on the 6-D pose error of the grasp point (position in metres,
orientation as a rotation vector scaled by ``ROT_LENGTH``), with Marquardt diagonal scaling
and adaptive damping. Joint limits from the URDF are enforced by clipping.

Paths: straight-line Cartesian interpolation (position + SLERP orientation) solved waypoint by
waypoint, or direct joint-space interpolation checked for static table clearance.

Speed: single uniform static limit derived from ARX X5 joint velocity limits
(5.0 rad/s * 0.04 s/action = 0.20 rad/action -> capped conservatively at 0.15 rad/action).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from riemann_rua.robot.control.chain import ArmChain, slide
from riemann_rua.robot.control.rig import ROBODOJO, Rig
from riemann_rua.robot.geometry import angle_between, log_so3, slerp

#: Metres of position error weighted equally to one radian of orientation error.
ROT_LENGTH = 0.12
#: IK convergence tolerances.
POS_TOL = 0.002
ROT_TOL = math.radians(1.0)
#: Relative joint-travel weights when selecting among valid IK branches.
TRAVEL_WEIGHTS = np.array([2.0, 2.0, 1.5, 1.0, 1.0, 0.5])
#: Static table-clearance margins (metres above table_z) for arm joints and fingertips.
JOINT_CLEARANCE = 0.015
TIP_CLEARANCE = 0.0015
#: Straight-line interpolation step limits per waypoint.
LINE_STEP_M = 0.02
LINE_STEP_RAD = math.radians(8.0)
#: Maximum joint jump between consecutive straight-line waypoints (singularity guard).
LINE_JUMP_RAD = 0.6
#: Uniform per-action joint limit (rad/action), 75% of ARX X5 5.0 rad/s * 0.04 s/step.
MAX_JOINT_STEP_RAD = 0.15


@dataclass(frozen=True)
class Speed:
    """Uniform static per-action motion limits."""

    line_m: float = LINE_STEP_M
    line_rad: float = LINE_STEP_RAD
    joint: float = MAX_JOINT_STEP_RAD
    fine_m: float = LINE_STEP_M
    fine_rad: float = LINE_STEP_RAD


SPEEDS: dict[str, Speed] = {
    "v1": Speed(),
}


def speed_named(name: str) -> Speed:
    try:
        return SPEEDS[name]
    except KeyError:
        raise ValueError(f"unknown motion speed {name!r}; known: {', '.join(SPEEDS)}") from None


@dataclass
class Solution:
    q: np.ndarray
    pos_err: float
    rot_err: float
    problems: list[str] = field(default_factory=list)

    @property
    def reached(self) -> bool:
        return self.pos_err <= POS_TOL and self.rot_err <= ROT_TOL

    @property
    def clear(self) -> bool:
        return not self.problems


def pose_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """[dp (m); rotation vector taking current to target in the world frame (rad)]."""
    dp = target[:3, 3] - current[:3, 3]
    w = log_so3(target[:3, :3] @ current[:3, :3].T)
    return np.concatenate([dp, w])


def refine(
    chain: ArmChain,
    target: np.ndarray,
    q0,
    *,
    reach: float | None = None,
    iterations: int = 160,
) -> Solution:
    """Levenberg-Marquardt IK from ``q0`` toward the grasp-point pose ``target``."""
    scale = np.array([1.0, 1.0, 1.0, ROT_LENGTH, ROT_LENGTH, ROT_LENGTH])
    q = chain.clip(q0)
    jac, pose = chain.jacobian(q, reach)
    err = pose_error(target, pose)
    cost = float(np.sum((scale * err) ** 2))
    damping = 1e-3
    for _ in range(iterations):
        if np.linalg.norm(err[:3]) < 2e-4 and np.linalg.norm(err[3:]) < math.radians(0.05):
            break
        jw = jac * scale[:, None]
        ew = err * scale
        h = jw.T @ jw
        g = jw.T @ ew
        step = np.linalg.solve(h + damping * (np.diag(np.diag(h)) + 1e-9 * np.eye(6)), g)
        big = float(np.max(np.abs(step)))
        if big > 0.4:
            step *= 0.4 / big
        trial = chain.clip(q + step)
        trial_jac, trial_pose = chain.jacobian(trial, reach)
        trial_err = pose_error(target, trial_pose)
        trial_cost = float(np.sum((scale * trial_err) ** 2))
        if trial_cost < cost:
            q, jac, err, cost = trial, trial_jac, trial_err, trial_cost
            damping = max(damping / 4.0, 1e-7)
        else:
            damping = min(damping * 6.0, 1e4)
            if damping >= 1e4:
                break
    pos_err = float(np.linalg.norm(err[:3]))
    rot_err = float(np.linalg.norm(err[3:]))
    return Solution(q=q, pos_err=pos_err, rot_err=rot_err, problems=clearance_problems(chain, q))


def clearance_problems(chain: ArmChain, q) -> list[str]:
    """Static table-clearance check for arm joints and fingertips."""
    rig = chain.rig
    frames = chain.frames(q)
    problems = []
    names = ("shoulder", "upper arm", "elbow", "forearm", "wrist", "flange")
    for name, frame in list(zip(names, frames))[1:]:
        if _over_table(frame[:3, 3], rig) and frame[2, 3] < rig.table_z + JOINT_CLEARANCE:
            problems.append(f"{name} below the table top")
    tip = slide(frames[-1], rig.tip_reach)[:3, 3]
    if _over_table(tip, rig) and tip[2] < rig.table_z + TIP_CLEARANCE:
        problems.append("fingertips into the table")
    return problems


def lowest_z(rotation: np.ndarray, rig: Rig = ROBODOJO) -> float:
    """Lowest grasp-point z (rounded up to the mm) clearing the table for orientation ``rotation``."""
    down = -float(rotation[2, 0])
    tips = rig.table_z + TIP_CLEARANCE + (rig.tip_reach - rig.grasp_reach) * max(down, 0.0)
    flange = rig.table_z + JOINT_CLEARANCE - rig.grasp_reach * down
    return math.ceil(max(tips, flange) * 1000.0 - 1e-6) / 1000.0


def _over_table(p, rig: Rig = ROBODOJO) -> bool:
    return rig.table_x[0] <= p[0] <= rig.table_x[1] and rig.table_y[0] <= p[1] <= rig.table_y[1]


def travel(q_from, q_to) -> float:
    return float(np.sum(TRAVEL_WEIGHTS * np.abs(np.asarray(q_to) - np.asarray(q_from))))


def seeds_for(chain: ArmChain, current, extra=(), count: int = 6) -> list[np.ndarray]:
    """Deterministic multi-start IK seeds: current, wrist +/- pi, extra seeds, fixed-seed perturbations."""
    current = np.asarray(current, float)
    out = [current.copy()]
    for turn in (math.pi, -math.pi):
        q = current.copy()
        q[5] += turn
        if chain.within_range(q):
            out.append(q)
    out.extend(np.asarray(q, float) for q in extra)
    rng = np.random.default_rng(7)
    for _ in range(count):
        out.append(chain.clip(current + rng.normal(0.0, 0.7, 6)))
    return out


def solve(chain: ArmChain, target: np.ndarray, current, extra_seeds=()) -> tuple[Solution, list[Solution]]:
    """Best IK solution across deterministic seeds (minimum travel among reached & clear solutions)."""
    found = []
    for seed in seeds_for(chain, current, extra_seeds):
        sol = refine(chain, target, seed)
        found.append(sol)
        if sol.reached and sol.clear and travel(current, sol.q) < 1.0:
            break
    good = [s for s in found if s.reached and s.clear]
    if good:
        return min(good, key=lambda s: travel(current, s.q)), found
    return min(found, key=lambda s: (not s.clear, s.pos_err + ROT_LENGTH * s.rot_err)), found


# -- paths -----------------------------------------------------------------------------------------
@dataclass
class Path:
    waypoints: list[np.ndarray]
    kind: str  # "line" or "swing"
    note: str = ""
    dist: float = 0.0
    turn: float = 0.0
    legs: list[tuple[float, float]] = field(default_factory=list)


def line_path(
    chain: ArmChain,
    q_start,
    goal_q,
    goal_pose: np.ndarray,
    speed: Speed = SPEEDS["v1"],
) -> tuple[Path | None, str]:
    """Cartesian straight-line path from ``q_start`` to ``goal_pose``."""
    start_pose = chain.grasp_pose(q_start)
    dist = float(np.linalg.norm(goal_pose[:3, 3] - start_pose[:3, 3]))
    turn = angle_between(start_pose[:3, :3], goal_pose[:3, :3])
    n = max(1, math.ceil(dist / speed.fine_m), math.ceil(turn / speed.fine_rad))
    q = np.asarray(q_start, float)
    out = [q.copy()]
    legs, here = [], start_pose
    for i in range(1, n + 1):
        t = i / n
        pose = np.eye(4)
        pose[:3, :3] = slerp(start_pose[:3, :3], goal_pose[:3, :3], t)
        pose[:3, 3] = (1 - t) * start_pose[:3, 3] + t * goal_pose[:3, 3]
        sol = refine(chain, pose, q, iterations=60)
        if i == n and float(np.max(np.abs(sol.q - goal_q))) < 0.05:
            # Snap final waypoint to the verified goal_q on the same branch to avoid floating-point drift.
            goal_q = np.asarray(goal_q, float)
            sol = Solution(q=goal_q.copy(), pos_err=0.0, rot_err=0.0, problems=clearance_problems(chain, goal_q))
        if not (sol.pos_err <= 0.004 and sol.rot_err <= math.radians(3.0)):
            return None, f"the straight line leaves the arm's reach {100 * t:.0f}% of the way"
        if sol.problems:
            return None, f"the straight line runs into the table ({sol.problems[0]}) {100 * t:.0f}% of the way"
        if float(np.max(np.abs(sol.q - q))) > LINE_JUMP_RAD:
            return None, f"the straight line passes a wrist singularity {100 * t:.0f}% of the way"
        q = sol.q
        out.append(q.copy())
        there = chain.grasp_pose(q)
        legs.append((float(np.linalg.norm(there[:3, 3] - here[:3, 3])), angle_between(here[:3, :3], there[:3, :3])))
        here = there
    return Path(out, "line", dist=dist, turn=turn, legs=legs), ""


def swing_path(chain: ArmChain, q_start, goal_q, samples: int = 12) -> tuple[Path | None, str]:
    """Direct joint-space interpolation checked for static table clearance."""
    q0 = np.asarray(q_start, float)
    q1 = np.asarray(goal_q, float)
    for i in range(1, samples):
        q = q0 + (q1 - q0) * (i / samples)
        problems = clearance_problems(chain, q)
        if problems:
            return None, f"a direct joint swing would put the {problems[0]} on the way"
    return Path([q0.copy(), q1.copy()], "swing"), ""


def swing_curve(chain: ArmChain, q_start, goal_q, samples: int = 24) -> tuple[float, float]:
    """Deviation of a joint swing from the straight segment: (max offset m, max dip below lower end m)."""
    q0 = np.asarray(q_start, float)
    q1 = np.asarray(goal_q, float)
    a = chain.grasp_pose(q0)[:3, 3]
    b = chain.grasp_pose(q1)[:3, 3]
    ab = b - a
    length2 = float(ab @ ab)
    floor = min(float(a[2]), float(b[2]))
    off = dip = 0.0
    for i in range(1, samples):
        p = chain.grasp_pose(q0 + (q1 - q0) * (i / samples))[:3, 3]
        t = 0.0 if length2 < 1e-12 else min(1.0, max(0.0, float((p - a) @ ab) / length2))
        off = max(off, float(np.linalg.norm(p - (a + t * ab))))
        dip = max(dip, floor - float(p[2]))
    return off, dip


def to_actions(path: Path, max_step: float) -> list[np.ndarray]:
    """Uniform joint-step interpolation along ``path`` respecting ``max_step`` rad per action."""
    out = []
    for a, b in zip(path.waypoints[:-1], path.waypoints[1:]):
        n = max(1, math.ceil(float(np.max(np.abs(b - a))) / max_step))
        for i in range(1, n + 1):
            out.append(a + (b - a) * (i / n))
    return out


def actions_for(path: Path, speed: Speed = SPEEDS["v1"], *, empty: bool = False) -> list[np.ndarray]:
    """Per-action joint targets along ``path`` at uniform static ``speed``."""
    del empty
    return to_actions(path, speed.joint)
