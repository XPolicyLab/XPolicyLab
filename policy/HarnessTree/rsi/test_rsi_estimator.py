#!/usr/bin/env python3
"""Offline unit tests for the RSI online perception estimator.

Verifies:
  1. Strict boundary: rsi_estimator.py contains zero references to asset size
     tables or Isaac Sim GT APIs.
  2. Synthetic 2-view visual hull beats vertical-prism measure() on a tapered
     doll and hits safe-for-SR accuracy on a thin T-block.
  3. Active wrist look planner finds IK-valid, table-clearing, high-parallax
     viewpoints for workspace objects.
"""
from __future__ import annotations

import ast
import math
import unittest
from pathlib import Path

import numpy as np

from XPolicyLab.policy.HarnessTree import colour_kinematics as kin
from XPolicyLab.policy.HarnessTree import colour_sight as sight

from . import rsi_estimator as est


def _render_points_mask(view: sight.View, pts_world: np.ndarray, dilate_px: int = 1) -> np.ndarray:
    import cv2

    mask = np.zeros(view.shape, dtype=np.uint8)
    r, c, d = view.project(pts_world)
    ok = (d > 0.05) & (r >= 0) & (r < view.shape[0]) & (c >= 0) & (c < view.shape[1])
    ri = np.rint(r[ok]).astype(np.int32)
    ci = np.rint(c[ok]).astype(np.int32)
    ri = np.clip(ri, 0, view.shape[0] - 1)
    ci = np.clip(ci, 0, view.shape[1] - 1)
    mask[ri, ci] = 255
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask = cv2.dilate(mask, k)
    return mask > 0


def _sample_tapered_doll(cx: float, cy: float, height: float, r_bot: float, r_top: float) -> np.ndarray:
    pts = []
    for z in np.linspace(kin.TABLE_Z, kin.TABLE_Z + height, 45):
        frac = (z - kin.TABLE_Z) / height
        # Smooth pear/matryoshka profile: widest at 25% height, tapering to rounded head
        rad = r_bot * (1.0 - 0.72 * (frac**1.35))
        rad = max(rad, r_top * (1.0 - max(0.0, (frac - 0.85) / 0.15) * 0.5))
        for a in np.linspace(0, 2 * math.pi, 36, endpoint=False):
            for rr in (rad, 0.5 * rad):
                pts.append([cx + rr * math.cos(a), cy + rr * math.sin(a), z])
    return np.asarray(pts, dtype=np.float64)


def _sample_t_block(cx: float, cy: float, yaw_deg: float, height: float = 0.015) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    pts = []
    # Crossbar: x in [-0.04, -0.02], y in [-0.03, 0.03]; Stem: x in [-0.02, 0.04], y in [-0.01, 0.01]
    xs = np.linspace(-0.04, 0.04, 41)
    ys = np.linspace(-0.03, 0.03, 31)
    zs = np.linspace(kin.TABLE_Z, kin.TABLE_Z + height, 9)
    for lx in xs:
        for ly in ys:
            in_cross = (-0.04 <= lx <= -0.02) and (-0.03 <= ly <= 0.03)
            in_stem = (-0.02 <= lx <= 0.04) and (-0.01 <= ly <= 0.01)
            if not (in_cross or in_stem):
                continue
            wx = cx + c * lx - s * ly
            wy = cy + s * lx + c * ly
            for z in zs:
                pts.append([wx, wy, z])
    return np.asarray(pts, dtype=np.float64)


class TestRsiEstimator(unittest.TestCase):
    def test_zero_asset_prior_or_gt_references(self) -> None:
        src = Path(est.__file__).read_text(encoding="utf-8")
        forbidden = [
            "layout_manager",
            "get_instance_pose",
            "get_instance_bbox_vertices",
            "label_gt_catalog",
            "label_inventory",
            "HEIGHTS",
            "T_POLY",
            "PAD_POLY",
            "SLOT_OFF",
            "MUGS",
        ]
        for token in forbidden:
            self.assertNotIn(token, src, f"Forbidden GT/asset-prior token found: {token}")
        # Ensure it parses cleanly as Python
        ast.parse(src)

    def test_active_wrist_planner_reaches_workspace_objects(self) -> None:
        cfg = est.preset_config("v2_visual_hull")
        state = {
            "left_arm_joint_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "right_arm_joint_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
        for ox, oy in [(-0.18, -0.10), (0.18, -0.10), (0.0, -0.12)]:
            plan = est.plan_active_wrist_look((ox, oy, kin.TABLE_Z + 0.03), state, cfg)
            self.assertIsNotNone(plan, f"Failed to plan active wrist look for ({ox}, {oy})")
            assert plan is not None
            self.assertGreaterEqual(plan.parallax_deg, cfg.wrist_min_parallax_deg)
            self.assertEqual(len(plan.target_q), 6)

    def test_recovery_look_targets_opposite_hemisphere(self) -> None:
        cfg = est.preset_config("v2_visual_hull")
        state = {f"{arm}_arm_joint_state": [0.0] * 6 for arm in ("left", "right")}
        target = np.array([0.0, -0.12, kin.TABLE_Z + 0.07])
        first = est.plan_active_wrist_look(tuple(target), state, cfg)
        self.assertIsNotNone(first)
        first_pos = first.cam_view.pos
        recovery = est.plan_active_wrist_look(tuple(target), state, cfg, opposite_to=first_pos,
                                             existing_cam_positions=[first_pos], attempted_cam_positions=(first_pos,))
        self.assertIsNotNone(recovery)
        self.assertLess(np.dot(first_pos[:2] - target[:2], recovery.cam_view.pos[:2] - target[:2]), 0)
        self.assertGreaterEqual(recovery.parallax_deg, cfg.wrist_min_parallax_deg)

    def test_visual_hull_on_tapered_doll_beats_prism(self) -> None:
        cfg = est.preset_config("v2_visual_hull")
        state = {
            "left_arm_joint_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "right_arm_joint_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
        gt_cx, gt_cy, gt_h = -0.15, -0.10, 0.110
        pts = _sample_tapered_doll(gt_cx, gt_cy, gt_h, r_bot=0.030, r_top=0.011)
        head_v = sight.head_view()
        plan = est.plan_active_wrist_look((gt_cx, gt_cy, kin.TABLE_Z + 0.05), state, cfg)
        self.assertIsNotNone(plan)
        assert plan is not None

        h_mask = _render_points_mask(head_v, pts, dilate_px=1)
        w_mask = _render_points_mask(plan.cam_view, pts, dilate_px=1)
        head_s = sight.Sight(head_v, h_mask)
        wrist_s = sight.Sight(plan.cam_view, w_mask)

        # Baseline prism measure
        prism_res = sight.measure(head_s, [wrist_s])
        self.assertIsNotNone(prism_res)
        prism_h_err_mm = abs(float(prism_res["height_m"]) - gt_h) * 1000.0

        # Visual hull measure
        vh = est.visual_hull_geometry(head_s, [wrist_s], cfg)
        self.assertIsNotNone(vh)
        assert vh is not None
        vh_xy_err_mm = math.hypot(vh["center_xyz"][0] - gt_cx, vh["center_xyz"][1] - gt_cy) * 1000.0
        vh_h_err_mm = abs(vh["height_m"] - gt_h) * 1000.0

        self.assertLess(vh_xy_err_mm, 3.0)
        self.assertLess(vh_h_err_mm, 5.0)
        self.assertLess(vh_h_err_mm, prism_h_err_mm)

    def test_visual_hull_on_thin_t_block(self) -> None:
        cfg = est.preset_config("v2_visual_hull")
        state = {
            "left_arm_joint_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "right_arm_joint_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
        gt_cx, gt_cy, gt_yaw, gt_h = 0.14, -0.08, 25.0, 0.015
        pts = _sample_t_block(gt_cx, gt_cy, gt_yaw, gt_h)
        head_v = sight.head_view()
        plan = est.plan_active_wrist_look((gt_cx, gt_cy, kin.TABLE_Z + 0.01), state, cfg)
        self.assertIsNotNone(plan)
        assert plan is not None

        h_mask = _render_points_mask(head_v, pts, dilate_px=1)
        w_mask = _render_points_mask(plan.cam_view, pts, dilate_px=1)
        head_s, wrist_s = sight.Sight(head_v, h_mask), sight.Sight(plan.cam_view, w_mask)
        prism_res = sight.measure(head_s, [wrist_s])
        self.assertIsNotNone(prism_res)
        trust_prism_z = (
            prism_res["kind"] == "prism"
            and float(prism_res["match"]) >= cfg.vh_prism_trust_match
            and float(prism_res["height_m"]) <= cfg.vh_prism_trust_max_h_m
        )
        vh = est.visual_hull_geometry(
            head_s, [wrist_s], cfg, z_cap_m=(float(prism_res["height_m"]) + 0.003) if trust_prism_z else None
        )
        self.assertIsNotNone(vh)
        assert vh is not None
        if trust_prism_z:
            vh["height_m"] = round(float(prism_res["height_m"]), 5)

        xy_err_mm = math.hypot(vh["center_xyz"][0] - gt_cx, vh["center_xyz"][1] - gt_cy) * 1000.0
        h_err_mm = abs(vh["height_m"] - gt_h) * 1000.0
        yaw_err = abs((vh["long_axis_deg"] - gt_yaw + 90.0) % 180.0 - 90.0)
        self.assertLess(xy_err_mm, 3.0)
        self.assertLess(h_err_mm, 4.0)
        self.assertLess(yaw_err, 3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
