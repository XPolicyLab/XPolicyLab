"""Offline tests for singularity-free SE(3), URDF FK/IK, online base calibration,
time-synchronized bimanual capsule collision checking, and elevated clear-arc planning."""

from __future__ import annotations

import math
import numpy as np
import pytest

from knowin_agent.backends.robodojo.kinematics import ArxPlanner
from knowin_agent.core.se3 import Pose, rot_slerp, rot_x, rot_y, rot_z, so3_exp, so3_log
from knowin_agent.robot_model.arx_x5 import ArxModel, segment_distance


def _pose(xyz, yaw=0.0, pitch=90.0, roll=0.0) -> Pose:
    return Pose.from_rot_pos(rot_z(yaw) @ rot_y(pitch) @ rot_x(roll), xyz)


def test_se3_exact_pi_rotation_roundtrip_and_slerp():
    axes = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0),
        np.array([1.0, 2.0, -3.0]) / math.sqrt(14.0),
        np.array([-0.3, 0.7, -0.64807407]),
    ]
    eye = np.eye(3)
    for axis in axes:
        axis = axis / np.linalg.norm(axis)
        rot_pi = so3_exp(axis * math.pi)
        assert np.allclose(rot_pi @ rot_pi.T, eye, atol=1e-12)
        assert abs(np.linalg.det(rot_pi) - 1.0) < 1e-12
        # Verify exact half-turn rotation (R @ v = -v for v perp to axis, R @ axis = axis).
        assert np.allclose(rot_pi @ axis, axis, atol=1e-12)

        w = so3_log(rot_pi)
        assert abs(float(np.linalg.norm(w)) - math.pi) < 1e-9
        rot_back = so3_exp(w)
        assert np.allclose(rot_back, rot_pi, atol=1e-9)

        # SLERP from I to R_pi must stay orthogonal and hit exact endpoints & midpoint pi/2.
        r0 = rot_slerp(eye, rot_pi, 0.0)
        r_mid = rot_slerp(eye, rot_pi, 0.5)
        r1 = rot_slerp(eye, rot_pi, 1.0)
        assert np.allclose(r0, eye, atol=1e-9)
        assert np.allclose(r1, rot_pi, atol=1e-9)
        assert np.allclose(r_mid @ r_mid, rot_pi, atol=1e-9)


def test_pose_quaternion_roundtrip_across_shepperd_branches():
    rng = np.random.default_rng(7)
    for _ in range(50):
        vec = rng.normal(size=3)
        angle = rng.uniform(0.0, math.pi)
        axis = vec / np.linalg.norm(vec)
        rot = so3_exp(axis * angle)
        p = Pose.from_matrix(np.block([[rot, np.array([[0.1], [-0.2], [0.9]])], [np.zeros((1, 3)), np.ones((1, 1))]]))
        assert np.allclose(p.rotation(), rot, atol=1e-9)
        pos_err, rot_err = p.errors_to(Pose.from_array(p.array()))
        assert pos_err < 1e-12 and rot_err < 1e-9


def test_arx_urdf_fk_ik_roundtrip_and_online_base_calibration():
    model = ArxModel()
    planner = ArxPlanner(model)

    for arm in ("left", "right"):
        q_true = np.array([0.25 if arm == "left" else -0.25, 0.65, 0.75, -0.85, 0.15, 0.10], dtype=np.float64)
        target = model.fk(arm, q_true)
        q_sol, pos_err, rot_err = planner.solve_ik(arm, target, seed=np.zeros(6))
        assert q_sol is not None
        assert pos_err < 1e-3, f"pos_err={pos_err}"
        assert rot_err < 1e-2, f"rot_err={rot_err}"
        fk_sol = model.fk(arm, q_sol)
        e_pos, e_rot = fk_sol.errors_to(target)
        assert e_pos < 1e-3 and e_rot < 1e-2

    # Perturb base offset synthetically and verify t=0 online proprioceptive calibration recovers exact FK.
    shift = np.array([0.014, -0.009, 0.006])
    yaw_err = so3_exp(np.array([0.0, 0.0, 0.03]))
    t_delta = np.eye(4)
    t_delta[:3, :3] = yaw_err
    t_delta[:3, 3] = shift

    q_obs = {
        "left": np.array([0.1, 0.5, 0.6, -0.7, 0.05, 0.0]),
        "right": np.array([-0.1, 0.5, 0.6, -0.7, -0.05, 0.0]),
    }
    obs_ee = {arm: Pose.from_matrix(t_delta @ model.fk(arm, q).matrix()) for arm, q in q_obs.items()}
    cal_report = model.calibrate_from_proprioception({arm: (q_obs[arm], obs_ee[arm]) for arm in ("left", "right")})
    assert model.calibrated_from_proprioception is True
    for arm in ("left", "right"):
        assert cal_report[arm]["fk_pos_err_mm"] < 1e-3
        pos_res, rot_res = model.fk_residual(arm, q_obs[arm], obs_ee[arm])
        assert pos_res < 1e-6 and rot_res < 1e-6


def test_segment_distance_and_bimanual_capsule_collision_rejection():
    # Skew & intersecting segments
    assert abs(segment_distance(np.array([0, 0, 0.0]), np.array([1, 0, 0.0]), np.array([0.5, -1, 0.0]), np.array([0.5, 1, 0.0]))) < 1e-12
    assert abs(segment_distance(np.array([0, 0, 0.0]), np.array([1, 0, 0.0]), np.array([0, 0, 0.5]), np.array([1, 0, 0.5])) - 0.5) < 1e-12

    model = ArxModel()
    planner = ArxPlanner(model)
    # Drive both arms to the exact same overlapping centerline point -> must fail inter-arm capsule clearance.
    center_target = _pose([0.0, -0.15, 0.98], yaw=90.0, pitch=90.0, roll=0.0)
    ql, _, _ = planner.solve_ik("left", center_target)
    qr, _, _ = planner.solve_ik("right", center_target)
    assert ql is not None and qr is not None
    clr = planner.inter_arm_clearance(ql, qr)
    assert clr["clearance_m"] < 0.0

    # Time-synchronized bimanual planner must reject simultaneous collision at the shared point.
    q0_l = np.array([0.0, 0.5, 0.6, -0.8, 0.0, 0.0])
    q0_r = np.array([0.0, 0.5, 0.6, -0.8, 0.0, 0.0])
    ok, _, reason, min_clr = planner.plan_bimanual({"left": q0_l, "right": q0_r}, {"left": center_target, "right": center_target})
    assert ok is False
    assert (reason is not None and "collision" in reason.lower()) or min_clr < 0.008


def test_joint_planner_automatic_elevated_clear_arc_on_dip():
    model = ArxModel()
    planner = ArxPlanner(model)
    # Two poses across left arm workspace above tabletop where straight joint interpolation dips downward.
    p_start = _pose([-0.42, -0.18, 0.96], yaw=90.0, pitch=90.0, roll=0.0)
    p_end = _pose([-0.10, -0.12, 0.96], yaw=0.0, pitch=90.0, roll=0.0)
    q_start, _, _ = planner.solve_ik("left", p_start)
    assert q_start is not None

    plan = planner.plan_joint("left", q_start, p_end, dip_margin_m=0.015, auto_elevate=True)
    assert plan.ok is True
    assert len(plan.waypoints) >= 2
    min_endpoint_z = min(
        float(model.tip_position(model.fk("left", q_start))[2]),
        float(model.tip_position(p_end)[2]),
    )
    for q in plan.waypoints:
        tip_z = float(model.tip_position(model.fk("left", q))[2])
        assert tip_z >= min_endpoint_z - 0.016
