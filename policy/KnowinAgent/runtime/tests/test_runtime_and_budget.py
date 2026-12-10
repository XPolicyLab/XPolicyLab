"""Offline tests for concurrent dual-arm BudgetGovernor, thin-object grasp retention,
derivative-aware stall detection, SceneLedger short moves, and atomic dual-arm execution."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import numpy as np

from knowin_agent.backends.base import ArmCommand
from knowin_agent.backends.mock import MockBackend, demo_world
from knowin_agent.core.recorder import RunRecorder
from knowin_agent.core.se3 import Pose, rot_x, rot_y, rot_z
from knowin_agent.runtime.engine import RobotRuntime
from knowin_agent.runtime.scene_ledger import SceneLedger


def _pose(xyz, yaw=0.0, pitch=90.0, roll=0.0) -> Pose:
    return Pose.from_rot_pos(rot_z(yaw) @ rot_y(pitch) @ rot_x(roll), xyz)


def test_budget_governor_concurrent_dual_arm_and_neutral_status(tmp_path: Path):
    be = demo_world(step_limit=80)
    rt = RobotRuntime(backend=be, segmenter=None, depth_source=None, recorder=RunRecorder(tmp_path), run_dir=tmp_path)
    gov = rt.governor
    gov.set_return_required(True)
    panel = gov.panel()
    assert "at_initial_pose" in panel
    assert panel["at_initial_pose"] is True
    assert all("scoring" not in k for k in panel)

    # Move both arms 20cm away symmetrically -> concurrent return home uses max(), not sum()!
    rt.motion.set_gripper("left", 0.0)
    obs = be.observe()
    p_l = Pose(obs.arms["left"].ee_pose.position + np.array([0.0, 0.20, -0.05]), obs.arms["left"].ee_pose.quaternion)
    p_r = Pose(obs.arms["right"].ee_pose.position + np.array([0.0, 0.20, -0.05]), obs.arms["right"].ee_pose.quaternion)
    rows_both = gov.origin_distance({"left": p_l, "right": p_r})
    rows_single = gov.origin_distance({"left": p_l, "right": obs.arms["right"].ee_pose})
    assert gov.home_actions(rows_both, include_release_and_lift=False) == gov.home_actions(
        rows_single, include_release_and_lift=False
    )
    assert gov.home_actions(rows_both, include_release_and_lift=True) > gov.home_actions(
        rows_both, include_release_and_lift=False
    )

    # Step limits are never read or used to intercept actions.
    assert gov.remaining() is None
    assert "native_steps_remaining" not in panel
    assert "usable_native_steps" not in panel
    assert gov.check_move("left", p_l, planned=200) is None
    assert gov.check_bimanual_move({"left": p_l, "right": p_r}, planned=200) is None
    res_move = rt.motion.move_to("left", p_l)
    assert res_move["status"] in ("tracking_reached", "path_blocked")

    # Demo-grounded soft pacing (1.2x demo_ref + 4.0s overhead): purely advisory, never blocks.
    class _StubDemoAnalyzer:
        def reference_ticks(self):
            return 200

    rt.demo_analyzer = _StubDemoAnalyzer()
    p_demo = gov.panel()
    assert p_demo["demo_reference_ticks"] == 200
    assert p_demo["pace_target_ticks"] == 340
    assert "pace_margin_ticks" in p_demo
    assert gov.check_move("left", p_l, planned=999) is None


class _CustomGripperMock(MockBackend):
    """Simulates thin/thick grasp opening profiles and optional drop or physical stall."""

    def __init__(
        self,
        *,
        closed_opening: float = 0.025,
        simulate_drop_at_step: int | None = None,
        simulate_stall: bool = False,
    ) -> None:
        super().__init__(step_limit=200)
        self._closed_opening = float(closed_opening)
        self._simulate_drop_at_step = simulate_drop_at_step
        self._simulate_stall = simulate_stall
        self._moves = 0

    def step(self, commands):
        self._moves += 1
        if self._simulate_stall:
            frozen = {
                a: ArmCommand(ee_pose=self._last.arms[a].ee_pose, gripper=commands[a].gripper, joints=self._last.arms[a].joints)
                for a in self.profile.arms
            }
            return super().step(frozen)
        out = super().step(commands)
        left = self._last.arms["left"]
        if commands["left"].gripper < 0.2:
            new_open = (
                0.002
                if (self._simulate_drop_at_step is not None and self._moves >= self._simulate_drop_at_step)
                else self._closed_opening
            )
            self._last.arms["left"] = replace(left, gripper_opening=new_open)
            out = replace(out, observation=self._last)
        return out


def test_thin_object_grasp_retention_no_false_drop_and_thick_drop_detected(tmp_path: Path):
    # Case 1: thin handle/sheet closing to opening=0.015 (below 0.040 thick baseline) -> MUST NOT trigger false 'dropped'
    be_thin = _CustomGripperMock(closed_opening=0.015, simulate_drop_at_step=None)
    rt_thin = RobotRuntime(backend=be_thin, segmenter=None, depth_source=None, recorder=RunRecorder(tmp_path / "thin"), run_dir=tmp_path / "thin")
    rt_thin.motion.set_gripper("left", 0.0)
    cur = be_thin.observe().arms["left"].ee_pose
    target = Pose(cur.position + np.array([0.0, 0.08, -0.06]), cur.quaternion)
    res_thin = rt_thin.motion.move_to("left", target, guard_drop=True)
    assert res_thin["status"] == "tracking_reached", f"thin object falsely interrupted: {res_thin}"

    # Case 2: thick object (opening=0.18) slipping out to 0.002 for >=2 ticks -> MUST detect 'dropped'
    be_drop = _CustomGripperMock(closed_opening=0.18, simulate_drop_at_step=7)
    rt_drop = RobotRuntime(backend=be_drop, segmenter=None, depth_source=None, recorder=RunRecorder(tmp_path / "drop"), run_dir=tmp_path / "drop")
    rt_drop.motion.set_gripper("left", 0.0)
    res_drop = rt_drop.motion.move_to("left", target, guard_drop=True)
    assert res_drop["status"] == "dropped"


def test_derivative_stall_guard_detects_true_physical_block(tmp_path: Path):
    be = _CustomGripperMock(simulate_stall=True)
    rt = RobotRuntime(backend=be, segmenter=None, depth_source=None, recorder=RunRecorder(tmp_path), run_dir=tmp_path)
    cur = be.observe().arms["left"].ee_pose
    target = Pose(cur.position + np.array([0.0, 0.12, -0.10]), cur.quaternion)
    res = rt.motion.move_to("left", target)
    assert res["status"] == "blocked"
    assert res["position_error_mm"] > 50.0


def test_scene_ledger_checks_short_moves_without_75mm_blind_spot():
    ledger = SceneLedger()
    ledger.record("obstacle_a", np.array([0.0, 0.0, 0.85]), length_m=0.08, width_m=0.08, top_z=0.92)
    # A short 60mm move crossing the obstacle must still compute clearance (no >=75mm blind spot!)
    start = np.array([-0.03, 0.0, 0.86])
    end = np.array([0.03, 0.0, 0.86])
    arch_z = ledger.required_transit_z(start, end, exempt_endpoints_m=0.015)
    assert arch_z is not None and arch_z >= 0.92


def test_atomic_bimanual_move_both(tmp_path: Path):
    be = demo_world()
    rt = RobotRuntime(backend=be, segmenter=None, depth_source=None, recorder=RunRecorder(tmp_path), run_dir=tmp_path)
    obs = be.observe()
    cl = obs.arms["left"].ee_pose
    cr = obs.arms["right"].ee_pose
    t_l = Pose(cl.position + np.array([0.0, 0.06, -0.06]), cl.quaternion)
    t_r = Pose(cr.position + np.array([0.0, 0.06, -0.06]), cr.quaternion)
    res = rt.motion.move_both({"left": t_l, "right": t_r})
    assert res["status"] == "tracking_reached"
    assert res["ticks"] >= 1


class _LaggyPhysxMock(MockBackend):
    """First-order PD actuator lag (45% convergence per tick) matching PhysX arm tracking delay."""

    def step(self, commands):
        blended = {}
        for arm, cmd in commands.items():
            cur_q = self._last.arms[arm].joints
            tgt_q = cmd.joints if cmd.joints is not None else cur_q
            next_q = cur_q + 0.45 * (np.asarray(tgt_q, dtype=np.float64) - cur_q)
            blended[arm] = ArmCommand(ee_pose=None, gripper=cmd.gripper, joints=next_q)
        return super().step(blended)


def test_closed_loop_waypoint_gating_converges_under_physx_lag_and_empty_air_holding(tmp_path: Path):
    be = _LaggyPhysxMock(step_limit=200)
    rt = RobotRuntime(backend=be, segmenter=None, depth_source=None, recorder=RunRecorder(tmp_path), run_dir=tmp_path)
    cur = be.observe().arms["left"].ee_pose
    target = Pose(cur.position + np.array([0.0, 0.12, -0.10]), cur.quaternion)
    res = rt.motion.move_to("left", target, precision=True)
    assert res["status"] == "tracking_reached", f"laggy arm failed to settle: {res}"
    assert res["position_error_mm"] <= 3.5, f"excessive undershoot under PhysX lag: {res}"

    # Closing on completely empty air (opening=0.000) MUST report holding='no' (never 'thin_uncertain')!
    g = rt.motion.set_gripper("left", 0.0)
    assert g["opening"] < 0.004
    assert g["holding"] == "no"
    assert rt.motion.holding_state("left")["holding"] == "no"
