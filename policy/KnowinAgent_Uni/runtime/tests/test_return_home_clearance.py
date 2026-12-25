"""return_home lifts by grasp-point height, budget reserves future-pose lift, and move_both reports lag telemetry."""

from __future__ import annotations

import math
from pathlib import Path

from knowin_agent.backends.mock import MockBackend
from knowin_agent.perception.types import Mask
from knowin_agent.program.api import ProgramAPI
from knowin_agent.runtime.budget import CLEAR_LIFT_TICKS, HOME_STEP_M, RETURN_CLEARANCE_M
from knowin_agent.runtime.engine import RobotRuntime


class _NoSeg:
    def segment(self, frame, query, *, min_score=0.4) -> list[Mask]:
        return []


def _low_arm_runtime(tmp_path: Path):
    rt = RobotRuntime(MockBackend(), segmenter=_NoSeg(), depth_source=None, run_dir=tmp_path)
    ns = ProgramAPI(rt, lambda _: None).namespace()
    sup_z = float(rt.support_z)
    res = ns["move_to"]("right", [0.18, -0.15, sup_z + 0.035], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    assert res["status"] == "tracking_reached"
    grasp_z = float(rt.grasp_point("right")[2])
    flange_z = float(rt.obs.arms["right"].ee_pose.position[2])
    assert grasp_z < sup_z + RETURN_CLEARANCE_M
    assert flange_z >= sup_z + RETURN_CLEARANCE_M
    return rt, ns, sup_z


def test_return_home_lifts_low_grasp_point_even_when_flange_is_high(tmp_path: Path) -> None:
    rt, ns, sup_z = _low_arm_runtime(tmp_path)
    lifts: list[float] = []
    move_to = rt.motion.move_to

    def recording_move_to(arm, target, *args, **kwargs):
        out = move_to(arm, target, *args, **kwargs)
        if str(kwargs.get("label", "")).endswith("_lift"):
            lifts.append(float(rt.grasp_point(arm)[2]))
        return out

    rt.motion.move_to = recording_move_to
    rh = ns["return_home"](arms=("right",), open_grippers=True)
    assert rh["at_origin"] is True
    assert lifts, "a low grasp point must be lifted before returning home"
    assert lifts[0] >= sup_z + RETURN_CLEARANCE_M - 0.01


def test_return_home_clears_tall_repositioned_container_flaps(tmp_path: Path) -> None:
    rt, ns, sup_z = _low_arm_runtime(tmp_path)
    # Record a tall open-flap container elsewhere on the table (simulating a container repositioned after locate).
    rt.ledger.record(
        "open_container",
        [0.05, -0.02, sup_z + 0.12],
        length_m=0.22,
        width_m=0.18,
        top_z=sup_z + 0.245,
        min_z=sup_z,
    )
    lifts: list[float] = []
    move_to = rt.motion.move_to

    def recording_move_to(arm, target, *args, **kwargs):
        out = move_to(arm, target, *args, **kwargs)
        if str(kwargs.get("label", "")).endswith("_lift"):
            lifts.append(float(rt.grasp_point(arm)[2]))
        return out

    rt.motion.move_to = recording_move_to
    rh = ns["return_home"](arms=("right",), open_grippers=True)
    assert rh["at_origin"] is True
    assert lifts and lifts[0] >= sup_z + 0.24


def test_return_home_closed_empty_jaws_lift_before_opening_near_cover(tmp_path: Path) -> None:
    rt, ns, sup_z = _low_arm_runtime(tmp_path)
    # Simulate an arm that just closed a hinged cover with closed empty jaws (opening == 0.0, holding == 'no').
    ns["set_gripper"]("right", 0.0)
    assert rt.motion.holding_state("right")["holding"] == "no"
    assert float(rt.obs.arms["right"].gripper_opening) <= 0.01

    events: list[tuple[str, float, float]] = []
    orig_move_to = rt.motion.move_to
    orig_set_grippers = rt.motion.set_grippers

    def rec_move_to(arm, target, *args, **kwargs):
        out = orig_move_to(arm, target, *args, **kwargs)
        if str(kwargs.get("label", "")).endswith("_lift"):
            events.append(("lift", float(rt.grasp_point(arm)[2]), float(rt.obs.arms[arm].gripper_opening)))
        return out

    def rec_set_grippers(values, *args, **kwargs):
        events.append(("open_before", float(rt.grasp_point("right")[2]), float(rt.obs.arms["right"].gripper_opening)))
        out = orig_set_grippers(values, *args, **kwargs)
        events.append(("open_after", float(rt.grasp_point("right")[2]), float(rt.obs.arms["right"].gripper_opening)))
        return out

    rt.motion.move_to = rec_move_to
    rt.motion.set_grippers = rec_set_grippers

    rh = ns["return_home"](arms=("right",), open_grippers=True)
    assert rh["at_origin"] is True
    assert float(rt.obs.arms["right"].gripper_opening) >= 0.99
    # Lift must happen FIRST while jaws are still closed (<= 0.01), and opening must happen AFTER lifting high!
    assert events[0][0] == "lift" and events[0][2] <= 0.01 and events[0][1] >= sup_z + 0.24
    open_ev = next(e for e in events if e[0] == "open_before")
    assert open_ev[1] >= sup_z + 0.24


def test_home_budget_reserves_ticks_for_grasp_point_lift(tmp_path: Path) -> None:
    rt, _, sup_z = _low_arm_runtime(tmp_path)
    with_lift = rt.governor.home_actions()
    without_lift = rt.governor.home_actions(include_release_and_lift=False)
    lift_m = sup_z + RETURN_CLEARANCE_M - float(rt.grasp_point("right")[2])
    assert with_lift - without_lift >= max(CLEAR_LIFT_TICKS, math.ceil(lift_m / HOME_STEP_M - 1e-9))


def test_move_both_reports_grasp_xyz_and_resistance_telemetry(tmp_path: Path) -> None:
    rt = RobotRuntime(MockBackend(), segmenter=_NoSeg(), depth_source=None, run_dir=tmp_path)
    ns = ProgramAPI(rt, lambda _: None).namespace()
    sup_z = float(rt.support_z)
    res = ns["both"](
        {"xyz": [-0.18, -0.15, sup_z + 0.08], "yaw": 0.0, "pitch": 90.0},
        {"xyz": [0.18, -0.15, sup_z + 0.08], "yaw": 0.0, "pitch": 90.0},
    )
    assert res["status"] == "tracking_reached"
    for arm in ("left", "right"):
        arm_rec = res["arms"][arm]
        assert "grasp_xyz" in arm_rec and len(arm_rec["grasp_xyz"]) == 3
        assert "lag_mm" in arm_rec
        assert "lag_vector_mm" in arm_rec and len(arm_rec["lag_vector_mm"]) == 3
        assert "resistance_axis" in arm_rec
