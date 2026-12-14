# SPDX-License-Identifier: Apache-2.0
# Compliance lineage and changes: docs/submission_compliance.md.
"""Turns high-level motion commands into per-step RoboDojo joint-space actions.

Every action specifies joint targets for both ARX X5 arms and both grippers. The idle arm
holds its last joint target and each gripper holds its last commanded opening. The driver
executes exact kinematic paths at uniform static speed, enforces static table clearance, and
reports factual pose, tracking error, lag, and gripper readings without rollout-tuned reflexes.
"""

from __future__ import annotations

import math
from typing import Callable, Protocol

import numpy as np

from riemann_rua.adapters.robodojo.clean import ik
from riemann_rua.robot.control.chain import arm_chain, slide
from dataclasses import replace as _replace_dc
from riemann_rua.robot.control.rig import ARMS, GripperModel, ROBODOJO, Rig
from riemann_rua.robot.geometry import FOLD_PITCH, angle_between, angles_of, display_angles, homogeneous, rotation_of, wrap_deg
from riemann_rua.robot.results import Grip, Homing, Move
from riemann_rua.adapters.robodojo.clean.state import Snapshot

#: Maximum settling steps after the last waypoint until joints converge or come to rest.
SETTLE_ACTIONS = 8
SETTLE_TOL = 0.01

#: Pure ARX X5 URDF linear gripper geometry (2 x 0.044 m stroke = 0.088 m) with static jam bound 0.90.
CLEAN_ROBODOJO = _replace_dc(
    ROBODOJO,
    gripper=GripperModel(
        gap=lambda reading, _squeezing=True: max(0.0, min(0.088, 0.088 * float(reading))),
        closed=0.01,
        jammed=0.90,
        leads=True,
        open_gap_m=0.088,
    ),
)
#: Thresholds for reporting factual reached / blocked flags on completed moves.
REACH_M = 0.01
REACH_DEG = 5.0
BLOCK_LAG_M = 0.005
#: Maximum actions for one gripper opening/closing transition.
GRIP_ACTIONS = 12
#: Near pitch = +/-90 deg (gimbal lock), fold roll into yaw for clean angle display.
FOLD_PITCH = 85.0
#: Tolerance (deg) for treating requested angles as unchanged from current held orientation.
SAME_DEG = 0.5


class EpisodeOver(Exception):
    """The episode has ended."""

    def __init__(self, verdict: dict | None = None, *, dispatched: bool = True):
        super().__init__("the episode is over")
        self.verdict = verdict or {}
        self.dispatched = bool(dispatched)


class MotionError(Exception):
    """A motion request had invalid arguments."""


class Link(Protocol):
    def act(self, action: dict) -> Snapshot: ...


def parse_opening(opening) -> float:
    if isinstance(opening, str):
        word = opening.strip().lower()
        if word in ("open", "opened"):
            return 1.0
        if word in ("close", "closed", "shut"):
            return 0.0
        raise MotionError(f"gripper opening must be 0..1, 'open' or 'close', not {opening!r}")
    try:
        value = float(opening)
    except (TypeError, ValueError):
        raise MotionError(f"gripper opening must be 0..1, 'open' or 'close', not {opening!r}") from None
    if not 0.0 <= value <= 1.0:
        raise MotionError(f"gripper opening must be between 0 (closed) and 1 (open), not {value}")
    return value


def display_angles(rot: np.ndarray) -> tuple[float, float, float]:
    """Euler (pitch, yaw, roll) in degrees, folding gimbal-locked roll near vertical into yaw."""
    p, y, r = angles_of(rot)
    if abs(p) >= FOLD_PITCH and r != 0.0:
        heading = math.degrees(math.atan2(-rot[1, 1], -rot[0, 1]))
        return (p, round((heading + 180.0) % 360.0 - 180.0, 2), 0.0)
    return (p, y, r)


class Driver:
    def __init__(
        self,
        link: Link,
        first: Snapshot,
        log: Callable[[dict], None] | None = None,
        speed: ik.Speed | None = None,
        rig: Rig = CLEAN_ROBODOJO,
    ):
        self.link = link
        self.speed = speed or ik.SPEEDS["v1"]
        self.rig = rig
        self.now = first
        arms = rig.arms
        self.chains = {arm: arm_chain(arm, rig) for arm in arms}
        self.start_q = {arm: first.arms[arm].joints.copy() for arm in arms}
        self.start_pose = {arm: slide(first.arms[arm].flange, rig.grasp_reach) for arm in arms}
        self.command = {arm: first.arms[arm].joints.copy() for arm in arms}
        self.grip_goal = {arm: float(np.clip(first.arms[arm].gripper, 0.0, 1.0)) for arm in arms}
        self.asked: dict[str, tuple[float, float, float] | None] = {arm: None for arm in arms}
        self.aim: dict[str, np.ndarray | None] = {arm: None for arm in arms}
        self.grasped = {arm: False for arm in arms}
        self.grip_low = {arm: float(first.arms[arm].gripper) for arm in arms}
        self.caught: dict[str, tuple[np.ndarray, int | None] | None] = {arm: None for arm in arms}
        self.trail = {arm: [first.arms[arm].joints.copy()] for arm in arms}
        self.actions = 0
        self.log = log or (lambda event: None)

    def new_turn(self) -> None:
        """Hook called when the turn's outputs have been presented to the model."""

    # -- low level -------------------------------------------------------------------------------
    def send(self, joints: dict[str, np.ndarray] | None = None) -> Snapshot:
        joints = joints or {}
        action = {}
        for arm in self.rig.arms:
            if arm in joints:
                self.command[arm] = np.asarray(joints[arm], float).copy()
            action[f"{arm}_arm_joint_state"] = np.asarray(self.command[arm], dtype=np.float32)
            action[f"{arm}_ee_joint_state"] = np.asarray([float(self.grip_goal[arm])], dtype=np.float32)
        try:
            self.now = self.link.act(action)
        except EpisodeOver as exc:
            if getattr(exc, "dispatched", True):
                self.actions += 1
            raise
        self.actions += 1
        for arm in self.rig.arms:
            self.grip_low[arm] = min(self.grip_low[arm], float(self.now.arms[arm].gripper))
            self.trail[arm] = [*self.trail[arm][-2:], self.now.arms[arm].joints.copy()]
        return self.now

    def grasp_pose(self, arm: str) -> np.ndarray:
        return slide(self.now.arms[arm].flange, self.rig.grasp_reach)

    def squeezing(self, arm: str) -> bool:
        return self.grip_goal[arm] <= 0.05

    def holding(self, arm: str) -> bool | None:
        """True: closed on something; False: open or closed fully; None: fingers did not close."""
        if not self.squeezing(arm):
            return False
        reading = self.now.arms[arm].gripper
        if reading >= self.rig.gripper.jammed:
            return None
        return reading > self.rig.gripper.closed

    def carrying(self, arm: str) -> bool:
        return self.grasped[arm] and self.holding(arm) is True

    def home_offset(self, arm: str) -> tuple[float, float]:
        pose = self.grasp_pose(arm)
        start = self.start_pose[arm]
        return (
            float(np.linalg.norm(pose[:3, 3] - start[:3, 3])),
            math.degrees(angle_between(pose[:3, :3], start[:3, :3])),
        )

    # -- goto ------------------------------------------------------------------------------------
    def goto(
        self,
        arm: str,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        grip=None,
        path: str = "auto",
        dry_run: bool = False,
        contact: bool = False,
        gentle: bool = False,
    ) -> Move:
        """Plan and execute a joint trajectory for ``arm`` to the requested grasp pose."""
        del gentle  # Uniform static speed is always used.
        arm = check_arm(arm)
        if path not in ("auto", "line", "swing"):
            raise MotionError("path must be 'auto', 'line', or 'swing'")
        chain = self.chains[arm]
        speed = self.speed
        q_now = self.now.arms[arm].joints.copy()
        pose_now = self.grasp_pose(arm)
        cur = self.asked[arm] if self.asked[arm] is not None else display_angles(pose_now[:3, :3])
        point = pose_now[:3, 3].copy() if xyz is None else _vec3(xyz, "xyz")
        if by is not None:
            point = point + _vec3(by, "by")
        want = (
            cur[0] if pitch is None else float(pitch),
            cur[1] if yaw is None else float(yaw),
            cur[2] if roll is None else float(roll),
        )
        goal_grip = None if grip is None else parse_opening(grip)
        if all(abs(wrap_deg(a - b)) <= SAME_DEG for a, b in zip(want, cur)):
            held = self.aim[arm] if self.aim[arm] is not None else pose_now[:3, :3]
            target = homogeneous(held, point)
        else:
            target = homogeneous(rotation_of(*want), point)

        table_z = self.rig.table_z
        if point[2] < table_z + 0.003:
            return self._refused(
                arm, point, want, pose_now,
                [f"z {point[2]:.3f} is at or below the table top ({table_z:.3f})"],
                self._alternatives(arm, point, want, q_now),
                dry_run=dry_run,
            )

        sol, found = ik.solve(chain, target, q_now, extra_seeds=[self.start_q[arm]])
        if not (sol.reached and sol.clear):
            reason = _miss_reason(sol, chain, target, found)
            alternatives = self._alternatives(arm, point, want, q_now)
            return self._refused(arm, point, want, pose_now, [reason], alternatives, dry_run=dry_run)

        final_pose = chain.grasp_pose(sol.q)
        notes: list[str] = []
        plan, why = None, ""
        if path in ("auto", "line"):
            plan, why = ik.line_path(chain, q_now, sol.q, final_pose, speed)
        if plan is None and path in ("auto", "swing"):
            swing, swing_why = ik.swing_path(chain, q_now, sol.q)
            if swing is None:
                why = f"{why}; {swing_why}" if why else swing_why
            else:
                off, dip = ik.swing_curve(chain, q_now, sol.q)
                curve = f"up to {100 * off:.0f} cm off the straight line" + (
                    f" and {100 * dip:.0f} cm below its lower end" if dip >= 0.005 else ""
                )
                if path == "auto":
                    notes.append(f"{why}; using joint-space swing ({curve})")
                elif off >= 0.01 or dip >= 0.005:
                    notes.append(f"joint-space swing curve: {curve}")
                plan = swing
        if plan is None:
            return self._refused(arm, point, want, pose_now, [why or "no clear path found"], dry_run=dry_run)

        actions = ik.actions_for(plan, speed)
        if dry_run:
            at = final_pose[:3, 3]
            return Move(
                arm=arm,
                reached=True,
                moved=False,
                target=tuple(float(v) for v in point),
                target_angles=want,
                at=tuple(float(v) for v in at),
                angles=display_angles(final_pose[:3, :3]),
                steps=len(actions) + 2,
                path=plan.kind,
                dry_run=True,
                notes=notes,
            )

        start_actions = self.actions
        closing = goal_grip is not None and goal_grip <= 0.05 and not self.squeezing(arm)
        if goal_grip is not None:
            self.grip_goal[arm] = goal_grip
            if goal_grip > 0.05:
                self.grasped[arm] = False
        self.asked[arm] = want
        self.aim[arm] = target[:3, :3].copy()
        self.grip_low[arm] = float(self.now.arms[arm].gripper)

        for q in actions:
            self.send({arm: q})

        final_q = actions[-1] if actions else sol.q
        self._settle({arm: final_q}, grip_arms=[arm] if goal_grip is not None else [], still=not contact)

        if closing:
            self.grasped[arm] = self.holding(arm) is True and self.grip_low[arm] > self.rig.gripper.closed
            if self.grasped[arm]:
                self.caught[arm] = (self.grasp_pose(arm)[:3, 3].copy(), self.now.step)

        dropped = False
        if self.grasped[arm] and self.squeezing(arm) and self.now.arms[arm].gripper <= self.rig.gripper.closed:
            self.grasped[arm] = False
            dropped = True
            notes.append("gripper closed fully during motion (object no longer between pads)")

        reading = self.now.arms[arm]
        pose = slide(reading.flange, self.rig.grasp_reach)
        err_m = float(np.linalg.norm(pose[:3, 3] - target[:3, 3]))
        err_deg = math.degrees(angle_between(pose[:3, :3], target[:3, :3]))
        lag = float(np.linalg.norm(chain.grasp_pose(final_q)[:3, 3] - pose[:3, 3]))
        blocked = lag > BLOCK_LAG_M
        if blocked:
            notes.append(f"arm lags commanded grasp point by {1000 * lag:.0f} mm")

        move = Move(
            arm=arm,
            reached=err_m <= REACH_M and err_deg <= REACH_DEG,
            moved=True,
            target=tuple(round(float(v), 4) for v in point),
            target_angles=want,
            at=tuple(round(float(v), 4) for v in pose[:3, 3]),
            angles=display_angles(pose[:3, :3]),
            err_mm=1000 * err_m,
            err_deg=err_deg,
            steps=self.actions - start_actions,
            path=plan.kind,
            blocked=blocked,
            dropped=dropped,
            lag_mm=1000 * lag,
            notes=notes,
        )
        self.log({
            "kind": "goto",
            "arm": arm,
            "target": list(map(float, point)),
            "angles": list(want),
            "steps": move.steps,
            "err_mm": round(move.err_mm, 1),
            "err_deg": round(err_deg, 1),
            "lag_mm": round(1000 * lag, 1),
            "path": plan.kind,
            **({"dropped": True} if dropped else {}),
            **({"contact": True} if contact else {}),
        })
        return move

    def _refused(self, arm, point, want, pose_now, notes, alternatives=(), dry_run=False) -> Move:
        move = Move(
            arm=arm,
            reached=False,
            moved=False,
            target=tuple(float(v) for v in point),
            target_angles=tuple(want),
            at=tuple(float(v) for v in pose_now[:3, 3]),
            angles=display_angles(pose_now[:3, :3]),
            dry_run=dry_run,
            notes=list(notes),
            alternatives=list(alternatives),
        )
        self.log({
            "kind": "goto_refused",
            "arm": arm,
            "target": list(map(float, point)),
            "angles": list(want),
            "notes": list(notes),
            "dry_run": bool(dry_run),
        })
        return move

    def _alternatives(self, arm: str, point, want, q_now) -> list[str]:
        """Factual kinematic reachability check for nearby poses (static grid)."""
        chain = self.chains[arm]
        out: list[str] = []
        pitch, yaw, roll = want
        low = ik.lowest_z(rotation_of(*want), self.rig)
        if point[2] < low:
            sol, _ = ik.solve(chain, homogeneous(rotation_of(*want), [point[0], point[1], low]), q_now)
            if sol.reached and sol.clear:
                out.append(f"z {low:.3f} (minimum table-clearing height at these angles)")
        for p in (60.0, 45.0, 30.0, 0.0):
            if p < pitch - 5.0:
                sol, _ = ik.solve(chain, homogeneous(rotation_of(p, yaw, roll), point), q_now)
                if sol.reached and sol.clear:
                    out.append(f"pitch {p:.0f} at the same point")
                    break
        for turn in (90.0, -90.0, 45.0, -45.0, 180.0):
            other_yaw = wrap_deg(yaw + turn)
            sol, _ = ik.solve(chain, homogeneous(rotation_of(pitch, other_yaw, roll), point), q_now)
            if sol.reached and sol.clear:
                out.append(f"yaw {other_yaw:.0f} at the same point and pitch")
                break
        other = other_arm(arm)
        sol, _ = ik.solve(self.chains[other], homogeneous(rotation_of(*want), point), self.now.arms[other].joints)
        if sol.reached and sol.clear:
            out.append(f"the {other} arm reaches this pose")
        return out

    def _settle(self, finals: dict[str, np.ndarray], grip_arms=(), still: bool = True) -> None:
        history = {arm: [self.now.arms[arm].gripper] for arm in grip_arms}
        for i in range(SETTLE_ACTIONS + 4):
            joints_done = all(
                float(np.max(np.abs(self.now.arms[a].joints - q))) < SETTLE_TOL
                for a, q in finals.items()
            )
            grip_done = all(_grip_still(history[a], self.grip_goal[a]) for a in grip_arms)
            if (joints_done or i >= SETTLE_ACTIONS) and grip_done:
                break
            self.send(finals)
            for a in grip_arms:
                history[a].append(self.now.arms[a].gripper)

    # -- gripper ---------------------------------------------------------------------------------
    def gripper(self, arm: str, opening) -> Grip:
        arm = check_arm(arm)
        goal = parse_opening(opening)
        before = self.now.arms[arm].gripper
        was_squeezing = self.squeezing(arm)
        self.grip_goal[arm] = goal
        start = self.actions
        history = [before]
        while self.actions - start < GRIP_ACTIONS:
            self.send()
            history.append(self.now.arms[arm].gripper)
            if self.actions - start >= 2 and _grip_still(history, goal):
                break
        if self.rig.gripper.leads and goal > before + 0.05:
            self.send()
            self.send()
        reading = self.now.arms[arm].gripper
        squeezing = goal <= 0.05
        holding = self.holding(arm) if squeezing else False
        if not squeezing or holding is not True:
            self.grasped[arm] = False
        elif not was_squeezing:
            self.grasped[arm] = True
            self.caught[arm] = (self.grasp_pose(arm)[:3, 3].copy(), self.now.step)
        notes: list[str] = []
        if holding is None:
            notes.append(f"gripper reading remained {reading:.2f} under close command")
        elif goal > 0.05 and reading < goal - 0.05:
            notes.append(f"gripper stopped at {reading:.2f} (commanded {goal:.2f})")
        elif 0.05 < goal < 0.95 and reading > goal + 0.05:
            notes.append(f"gripper stopped at {reading:.2f} (commanded {goal:.2f})")
        grip = Grip(
            arm=arm,
            opening=round(reading, 3),
            width_m=self.rig.gripper.gap(reading, squeezing),
            holding=holding,
            steps=self.actions - start,
            goal=goal,
            notes=notes,
        )
        self.log({
            "kind": "gripper",
            "arm": arm,
            "goal": goal,
            "reading": reading,
            "steps": grip.steps,
            "holding": grip.holding,
        })
        return grip

    # -- home and wait ---------------------------------------------------------------------------
    def home(self, arm: str = "both") -> Homing:
        arms = list(self.rig.arms) if arm in ("both", None, "all") else [check_arm(arm)]
        start = self.actions
        notes: list[str] = []
        moving = [a for a in arms if self.home_offset(a)[0] > 0.005 or self.home_offset(a)[1] > 2.0]
        for a in moving:
            pose = self.grasp_pose(a)
            if pose[2, 3] < self.start_pose[a][2, 3] - 0.02:
                for lift in (0.06, 0.04, 0.02):
                    goal = pose.copy()
                    goal[2, 3] += lift
                    sol = ik.refine(self.chains[a], goal, self.now.arms[a].joints)
                    if not (sol.reached and sol.clear):
                        continue
                    plan, _ = ik.line_path(self.chains[a], self.now.arms[a].joints, sol.q, goal, self.speed)
                    if plan is None:
                        continue
                    for q in ik.actions_for(plan, self.speed):
                        self.send({a: q})
                    break
        for a in arms:
            self.asked[a] = None
            self.aim[a] = None
        if moving:
            paths = {
                a: ik.actions_for(ik.Path([self.now.arms[a].joints.copy(), self.start_q[a].copy()], "swing"), self.speed)
                for a in moving
            }
            n = max(len(p) for p in paths.values())
            for i in range(n):
                self.send({a: p[min(i, len(p) - 1)] for a, p in paths.items()})
            self._settle({a: self.start_q[a] for a in moving})
        drops: list[str] = []
        for a in arms:
            if self.grasped[a] and self.squeezing(a) and self.now.arms[a].gripper <= self.rig.gripper.closed:
                self.grasped[a] = False
                drops.append(f"{a}: gripper closed fully during homing")
        result = Homing(
            arms={a: (1000 * self.home_offset(a)[0], self.home_offset(a)[1]) for a in arms},
            steps=self.actions - start,
            notes=drops + notes,
            dropped=bool(drops),
        )
        self.log({"kind": "home", "arms": arms, "steps": result.steps, **({"dropped": True} if drops else {})})
        return result

    def wait(self, n: int) -> int:
        n = int(n)
        if n < 1 or n > 200:
            raise MotionError(f"wait(n): n must be 1..200 (one step is {self.rig.step_s:g} s)")
        for _ in range(n):
            self.send()
        self.log({"kind": "wait", "steps": n})
        return n


def other_arm(arm: str) -> str:
    return "right" if arm == "left" else "left"


def check_arm(arm) -> str:
    if arm not in ARMS:
        raise MotionError(f"arm must be 'left' or 'right', not {arm!r}")
    return arm


def _vec3(v, name: str) -> np.ndarray:
    try:
        a = np.asarray(v, float).reshape(-1)
    except (TypeError, ValueError):
        raise MotionError(f"{name} must be three numbers (x, y, z) in metres") from None
    if a.size != 3 or not np.all(np.isfinite(a)):
        raise MotionError(f"{name} must be three numbers (x, y, z) in metres")
    return a


def _grip_still(history: list[float], goal: float) -> bool:
    if len(history) >= 2 and abs(history[-1] - goal) < 0.01 and abs(history[-2] - goal) < 0.01:
        return True
    return len(history) >= 3 and abs(history[-1] - history[-2]) < 0.004 and abs(history[-2] - history[-3]) < 0.004


def _miss_reason(sol: ik.Solution, chain, goal, found=()) -> str:
    stuck = next((s for s in found if s.reached and s.problems), None)
    if stuck is None and sol.problems:
        stuck = sol
    if stuck is not None:
        return f"reaching this pose would put the {stuck.problems[0]}"
    base = chain.base[:3, 3]
    dist = float(np.linalg.norm(goal[:3, 3][:2] - base[:2]))
    return (
        f"out of the {chain.name} arm's reach (closest: {100 * sol.pos_err:.1f} cm and "
        f"{math.degrees(sol.rot_err):.0f}° off; point is {dist:.2f} m from arm base)"
    )
