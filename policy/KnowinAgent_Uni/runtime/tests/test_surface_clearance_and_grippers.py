"""Unit tests for general framework support-plane calibration, fingertip clearance, and dual-arm grippers:
1. Clutter-robust stereo support-plane calibration preserving proprioceptive elevation.
2. Flush fingertip support clearance (-3 mm compliance) and honest surface-clip IK diagnostics.
3. Simultaneous dual-arm gripper actuation via set_grippers(), both(..., gripper=...), and return_home().
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from knowin_agent.backends.mock import MockBackend
from knowin_agent.backends.robodojo.kinematics import ArxPlanner
from knowin_agent.perception import perceiver as perceiver_mod
from knowin_agent.perception.perceiver import Perceiver
from knowin_agent.perception.types import Mask
from knowin_agent.program.api import ProgramAPI
from knowin_agent.robot_model.arx_x5 import ArxModel
from knowin_agent.runtime.engine import RobotRuntime


class _NoSeg:
    def segment(self, frame, query, *, min_score=0.4) -> list[Mask]:
        return []


def _runtime(tmp_path: Path):
    rt = RobotRuntime(MockBackend(), segmenter=_NoSeg(), depth_source=None, run_dir=tmp_path)
    return rt, ProgramAPI(rt, lambda _: None).namespace()


def test_calibrate_support_plane_rejects_cluttered_upward_bias(monkeypatch) -> None:
    backend = MockBackend()
    obs = backend.observe()
    # Simulate a cluttered/textureless tabletop where stereo tie points land on objects 35-70 mm above 0.765 m.
    clutter_pts = np.array(
        [[0.0 + 0.02 * i, -0.15, 0.800 + 0.004 * (i % 5)] for i in range(20)],
        dtype=np.float64,
    )
    monkeypatch.setattr(
        perceiver_mod,
        "stereo_tie_points",
        lambda *args, **kwargs: (None, None, None, clutter_pts),
    )

    p = Perceiver(segmenter=_NoSeg(), depth_source=None, table_z=0.765, workspace_xy=((-0.7, 0.7), (-0.6, 0.5)))
    res = p.calibrate_support_plane(obs)
    assert res is None
    assert abs(float(p.table_z) - 0.765) < 1e-6

    # When table_z is None (no proprioceptive anchor), stereo still calibrates from the lowest cluster.
    p_unanchored = Perceiver(segmenter=_NoSeg(), depth_source=None, table_z=None, workspace_xy=((-0.7, 0.7), (-0.6, 0.5)))
    res_unanchored = p_unanchored.calibrate_support_plane(obs)
    assert res_unanchored is not None
    assert abs(float(p_unanchored.table_z) - 0.802) < 0.008


def test_calibrate_support_plane_keeps_table_cluster_despite_clutter_majority(monkeypatch) -> None:
    backend = MockBackend()
    obs = backend.observe()
    # 7 true table tie points at 0.767 m + 23 clutter tie points at 0.820 m (77% clutter!).
    table_pts = np.array([[0.05 * i, -0.2, 0.767] for i in range(7)], dtype=np.float64)
    clutter_pts = np.array([[0.02 * i - 0.2, -0.1, 0.820] for i in range(23)], dtype=np.float64)
    all_pts = np.vstack([table_pts, clutter_pts])
    monkeypatch.setattr(
        perceiver_mod,
        "stereo_tie_points",
        lambda *args, **kwargs: (None, None, None, all_pts),
    )

    p = Perceiver(segmenter=_NoSeg(), depth_source=None, table_z=0.765, workspace_xy=((-0.7, 0.7), (-0.6, 0.5)))
    res = p.calibrate_support_plane(obs)
    assert res is not None
    assert abs(float(p.table_z) - 0.767) < 0.002


def test_flush_tip_clearance_and_honest_surface_clip_diagnostics(tmp_path: Path) -> None:
    rt, ns = _runtime(tmp_path)
    sup_z = float(rt.support_z)

    # Flush tabletop vertical pinch (tip_z == support_z -> grasp_z == support_z + 0.013) MUST be reachable.
    flush = ns["check_reach"]([0.16, -0.18, sup_z + 0.013], yaw=0.0, pitch=90.0, arms=("right",))
    assert flush["right"]["reachable"] is True

    # Mild compliant vertical contact (tip_z == support_z - 0.002 -> grasp_z == support_z + 0.011) MUST be reachable.
    compliant = ns["check_reach"]([0.16, -0.18, sup_z + 0.011], yaw=0.0, pitch=90.0, arms=("right",))
    assert compliant["right"]["reachable"] is True

    # Deep penetration (tip_z == support_z - 0.008 -> grasp_z == support_z + 0.005) MUST be rejected WITH
    # an honest surface-clip reason rather than 'IK did not converge (closest miss 0.0 mm, 0.1 deg)'.
    clipped = ns["check_reach"]([0.16, -0.18, sup_z + 0.005], yaw=0.0, pitch=90.0, arms=("right",))
    assert clipped["right"]["reachable"] is False
    assert "clips calibrated support surface" in clipped["right"]["reason"]
    assert clipped["right"]["surface_margin_mm"] < 0.0

    # preflight_route also reports the honest surface-clip reason.
    pf = ns["preflight_route"]("right", [[0.16, -0.18, sup_z + 0.005]], yaw=0.0, pitch=90.0)
    assert pf["reachable"] is False
    assert "clips calibrated support surface" in pf["waypoints"][0]["reason"]

    # plan_line reports surface clipping rather than 'leaves the arm's reach'.
    flange_clip = rt.target_flange_pose([0.16, -0.18, sup_z + 0.005], yaw=0.0, pitch=90.0, frame="grasp", arm="right")
    plan = rt.planner.plan_line("right", rt.obs.arms["right"].joints, flange_clip)
    assert not plan.ok
    assert "clips calibrated support surface" in (plan.reason or "")


def test_simultaneous_grippers_and_both_with_gripper(tmp_path: Path) -> None:
    rt, ns = _runtime(tmp_path)
    sup_z = float(rt.support_z)

    # 1. Direct set_grippers closes both arms simultaneously in a single synchronized step sequence.
    g_close = ns["set_grippers"]({"left": 0.0, "right": "close"}, settle_steps=3)
    assert g_close["status"] == "command_sent"
    assert set(g_close["arms"].keys()) == {"left", "right"}
    assert g_close["arms"]["left"]["commanded"] == 0.0
    assert g_close["arms"]["right"]["commanded"] == 0.0
    assert float(rt.obs.arms["left"].gripper_command) == 0.0
    assert float(rt.obs.arms["right"].gripper_command) == 0.0

    # 2. Gripper-only both() opens both arms simultaneously.
    g_open = ns["both"]({"command": "open"}, {"gripper": 1.0}, settle_ticks=3)
    assert g_open["status"] == "command_sent"
    assert g_open["arms"]["left"]["commanded"] == 1.0
    assert g_open["arms"]["right"]["commanded"] == 1.0
    assert float(rt.obs.arms["left"].gripper_command) == 1.0
    assert float(rt.obs.arms["right"].gripper_command) == 1.0

    # 3. Combined pose + gripper both() moves both arms concurrently and then closes both grippers concurrently.
    combo = ns["both"](
        {"xyz": [-0.18, -0.18, sup_z + 0.08], "yaw": 0.0, "pitch": 90.0, "gripper": 0.0},
        {"xyz": [0.18, -0.18, sup_z + 0.08], "yaw": 0.0, "pitch": 90.0, "gripper": 0.0},
        settle_ticks=4,
    )
    assert combo["status"] == "tracking_reached"
    assert "grippers" in combo
    assert combo["arms"]["left"]["commanded"] == 0.0
    assert combo["arms"]["right"]["commanded"] == 0.0
    assert float(rt.obs.arms["left"].gripper_command) == 0.0
    assert float(rt.obs.arms["right"].gripper_command) == 0.0

    # 4. return_home(open_grippers=True) opens both closed grippers simultaneously before homing.
    ret = ns["return_home"](open_grippers=True)
    assert ret["at_origin"] is True
    assert float(rt.obs.arms["left"].gripper_command) == 1.0
    assert float(rt.obs.arms["right"].gripper_command) == 1.0
