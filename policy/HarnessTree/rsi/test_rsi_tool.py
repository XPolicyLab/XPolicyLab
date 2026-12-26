"""Offline adapter and overlay tests; no Isaac or SAM3 process is needed."""

import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import rsi_estimator, rsi_tool
from .rsi_overlay import REMOVED, overlay_source
from .rsi_tool import (TASKS, convert_scene, doll_calibration, doll_prompt_kind, estimate_for_skill,
                       make_wrist_executor, near_doll_segment, stock_wrist_segment, t_outline)


PROGRAMS = Path(__file__).resolve().parents[1] / "programs"


def measured_geom(length=0.11, width=0.081, height=0.027, yaw=37.0):
    return {"length_m": length, "width_m": width, "height_m": height, "long_axis_deg": yaw,
            "top_z": 0.76 + height, "center_xyz": [0.12, -0.2, 0.76 + height / 2]}


class GeometryTest(unittest.TestCase):
    def test_obb_fallback_uses_dimensions_and_yaw(self):
        fit = t_outline(measured_geom())
        np.testing.assert_allclose(np.ptp(fit.polygon, axis=0), [0.11, 0.081])
        self.assertEqual(fit.yaw_deg, 37)
        self.assertEqual(fit.centroid_x, 0)
        self.assertAlmostEqual(fit.top_z, 0.787)

    def test_noisy_footprint_falls_back_to_obb_instead_of_raising(self):
        noise = np.random.default_rng(0).normal(scale=0.002, size=(80, 2))
        fit = t_outline(measured_geom(), noise)
        np.testing.assert_allclose(np.ptp(fit.polygon, axis=0), [0.11, 0.081])
        self.assertEqual(fit.yaw_deg, 37)

    def test_t_footprint_recovers_cap_direction_and_measures_stem(self):
        xs, ys = np.meshgrid(np.linspace(-0.055, 0.055, 153), np.linspace(-0.0405, 0.0405, 123))
        inside = (xs < -0.024) | (np.abs(ys) < 0.012)
        angle = math.radians(37)
        cs, sn = math.cos(angle), math.sin(angle)
        points = np.c_[xs[inside], ys[inside]] @ np.array([[cs, sn], [-sn, cs]]) + [0.12, -0.2]
        fit = t_outline(measured_geom(yaw=-143), points)
        self.assertAlmostEqual(fit.yaw_deg, 37)
        np.testing.assert_allclose(np.ptp(fit.polygon, axis=0), [0.11, 0.081], atol=0.004)
        self.assertAlmostEqual(fit.polygon[4, 1] - fit.polygon[3, 1], 0.024, delta=0.002)
        self.assertLess(fit.centroid_x, 0)

    def test_pad_top_is_calibration_not_estimated_thickness(self):
        scene = {"task_name": TASKS[0], "estimates": [{"geom": measured_geom(height=0.02)},
                 {"geom": measured_geom(length=0.12, height=0.006), "is_flat_candidate": True}]}
        priors = convert_scene(scene, table_z=0.76)
        self.assertEqual(priors["PAD_TOP"], 0.76)
        self.assertEqual(priors["T_TOP"], 0.78)
        self.assertAlmostEqual(np.ptp(np.asarray(priors["PAD_POLY"])[:, 0]), 0.12)

    def test_push_keeps_best_block_when_a_spurious_mat_mask_appears(self):
        estimates = [
            {"cand_idx": 0, "prompt": "red T block", "match": 0.97, "sam3_score": 0.91,
             "geom": measured_geom(height=0.016, length=0.082, width=0.061)},
            {"cand_idx": 1, "prompt": "T shaped mat", "match": None, "sam3_score": 0.16,
             "geom": measured_geom(height=0.022, length=0.29, width=0.074)},
            {"cand_idx": 2, "prompt": "flat_table_target", "is_flat_candidate": True,
             "match": None, "sam3_score": 0.95,
             "geom": measured_geom(height=0.0, length=0.078, width=0.066)},
        ]
        priors = convert_scene({"task_name": TASKS[0], "estimates": estimates}, table_z=0.76)
        self.assertAlmostEqual(priors["T_TOP"], 0.776)
        self.assertEqual(priors["PAD_TOP"], 0.76)
        self.assertAlmostEqual(np.ptp(np.asarray(priors["T_POLY"])[:, 0]), 0.082)

    def test_doll_conversion_uses_scene_ladder_instead_of_weak_hull_dimensions(self):
        good = {"best_wrist_match": 0.9}
        estimates = [{"cand_idx": index, "views": 3, "match": 0.92, "active_looks": [good, good],
                      "prompt": "duck", "area_px": 100 * size**2,
                      "geom": measured_geom(height=0.04 * size, length=0.025 * size, width=0.02 * size)}
                     for index, size in enumerate((1, 2, 4, 5))]
        prism = {**measured_geom(height=0.11), "center_xyz": [-0.3, -0.2, 0.82]}
        weak = {**estimates[0], "cand_idx": 4, "match": 0.61, "active_looks": [good], "area_px": 900,
                "geom": measured_geom(height=0.24, length=0.01, width=0.008), "prism_geom_before_vh": prism}
        result = convert_scene({"task_name": TASKS[2], "estimates": [weak, *estimates]}, table_z=0.76)
        ladder = result["SIZE_LADDER"]
        self.assertEqual(ladder["cue"], "sam_area")
        self.assertEqual([doll["cand_idx"] for doll in result["DOLLS"]], [0, 1, 4, 2, 3])
        self.assertEqual(ladder["area_ratio"], [1, 4, 9, 16, 25])
        self.assertAlmostEqual(ladder["heights_m"][2], 0.12)
        self.assertAlmostEqual(ladder["grasp_width"][2], 0.075)
        self.assertAlmostEqual(ladder["hx"][2], 0.0435)
        self.assertEqual(result["DOLLS"][2]["center_xyz"], prism["center_xyz"])
        self.assertTrue(result["DOLLS"][2]["weak"])
        self.assertEqual(doll_prompt_kind(result["DOLLS"]), "duck")
        heights, ratios, tables, oblique, widths = doll_calibration(result, ("duck", "doll"), 0.29, 0.26, 30)
        # sam_area cue rebuilds metric HEIGHTS from gripper-limited widths × aspect
        self.assertEqual(ladder["cue"], "sam_area")
        self.assertEqual([round(height, 4) for height in heights],
                         [round(max(0.035, min(0.14, width * 1.85)), 4) for width in widths])
        self.assertIs(ratios, ladder["area_ratio"])
        self.assertEqual(tables["duck"], tables["doll"])
        self.assertEqual(len(tables["duck"]), 1)
        self.assertEqual(len(oblique), 5)
        self.assertLess(oblique[0], oblique[-1])
        self.assertTrue(all(0.028 <= width <= 0.072 for width in widths))
        for doll in result["DOLLS"]:
            doll["area_px"] *= 2
        doubled = doll_calibration(result, ("duck",), 0.29, 0.26, 30)[2]
        np.testing.assert_allclose(doubled["duck"], np.asarray(tables["duck"]) * 2)

    def test_passive_area_ladder_recovers_metric_heights_from_grip_widths(self):
        estimates = [{"cand_idx": index, "views": 1, "match": 0.4, "active_looks": [],
                      "prompt": "duck", "area_px": 100 * size**2,
                      "geom": measured_geom(height=0.03 * size, length=0.02 * size, width=0.02 * size)}
                     for index, size in enumerate((1, 2, 3, 4, 5))]
        result = convert_scene({"task_name": TASKS[2], "estimates": estimates}, table_z=0.76)
        self.assertEqual(result["SIZE_LADDER"]["height_scale"], "relative")
        heights, _, _, _, widths = doll_calibration(result, ("duck",), 0.29, 0.26, 30)
        self.assertTrue(all(left < right for left, right in zip(heights, heights[1:])))
        self.assertGreaterEqual(heights[0], 0.035)
        self.assertLessEqual(heights[-1], 0.14)
        self.assertAlmostEqual(heights[-1] / widths[-1], 1.85, places=2)

    def test_doll_estimation_is_passive_and_rejects_low_confidence_masks_before_geometry(self):
        robo = SimpleNamespace(_sam3=object(), _env=SimpleNamespace(
            get_obs=lambda: {"vision": {"cam_head": {"color": None}}}))
        candidates = [{"score": score} for score in (0.3, 0.98, 0.95, 0.93, 0.91, 0.89)]
        with (patch.object(rsi_estimator, "segment_head_candidates", return_value=candidates),
              patch.object(rsi_estimator, "estimate_scene_closed_loop", return_value={}) as measure,
              patch.object(rsi_tool, "convert_scene", return_value={})):
            estimate_for_skill(robo, TASKS[2])
        self.assertEqual(measure.call_args.kwargs["head_candidates"], candidates[1:])
        self.assertIsNone(measure.call_args.kwargs["execute_wrist_look"])
        cfg = measure.call_args.args[3]
        self.assertEqual(cfg.max_active_looks_per_object, 0)
        self.assertFalse(cfg.enable_visual_hull)

    def test_swap_selects_two_reliably_measured_color_instances(self):
        estimates = [{"geom": measured_geom(height=height), "prompt": prompt, "match": match}
                     for prompt, height, match in (("blue T block", 0.02, 0.9), ("red T block", 0.03, 0.91),
                                                   ("red T block", 0.08, 0.32), ("T-shaped block", 0.2, 0.1))]
        priors = convert_scene({"task_name": TASKS[1], "estimates": estimates}, table_z=0.76)
        self.assertAlmostEqual(priors["T_TOP"], 0.785)
        self.assertEqual(len(priors["T_YAW_DEG"]), 2)

    def test_swap_combines_obb_fallbacks_without_inventing_a_stem(self):
        estimates = [{"cand_idx": index, "geom": measured_geom(length=length, width=width),
                      "prompt": prompt, "match": 0.9}
                     for index, (length, width, prompt) in enumerate(
                         ((0.10, 0.06, "blue T block"), (0.12, 0.08, "red T block")))]
        noise = np.random.default_rng(0).normal(scale=0.002, size=(80, 2))
        priors = convert_scene({"task_name": TASKS[1], "estimates": estimates}, table_z=0.76,
                               footprints={0: noise, 1: noise})
        self.assertEqual(len(priors["T_POLY"]), 4)
        np.testing.assert_allclose(np.ptp(priors["T_POLY"], axis=0), [0.11, 0.07])

    def test_weak_doll_mask_association_uses_nearby_instance_not_top_score(self):
        from XPolicyLab.policy.HarnessTree.sam3_http_client import _encode_rgb_png

        def instance(score, row, col):
            mask = np.zeros((60, 80), dtype=np.uint8)
            mask[row:row + 5, col:col + 5] = 255
            return {"score": score, "mask": _encode_rgb_png(mask)}

        candidates = [instance(0.99, 7, 7), instance(0.7, 28, 38), instance(0.2, 28, 38)]
        api = SimpleNamespace(image=lambda camera: np.zeros((60, 80, 3), dtype=np.uint8),
                              _sam3=SimpleNamespace(_post=lambda path, payload: {"instances": candidates}))
        result = near_doll_segment(api, "yellow duck", "cam_head", (30, 40, 0.25),
                                   radius=10, min_score=0.4, min_area=20)
        self.assertEqual((result.centroid, result.score), ((30, 40), 0.7))

    def test_wrist_returns_the_look_frame_and_restores_joints(self):
        state = {f"{arm}_{key}": value for arm in ("left", "right")
                 for key, value in [("arm_joint_state", [0.0] * 6), ("ee_joint_state", [0.8])]}
        actions = []

        def step(action):
            actions.append(action)
            return {"state": action, "frame_id": len(actions)}, None, None, None

        callback = make_wrist_executor(SimpleNamespace(step=step), lambda obs: obs, {"state": state})
        capture = callback(SimpleNamespace(arm="right", target_q=[0.2] * 6))
        self.assertEqual(capture["frame_id"], 13)
        self.assertEqual(capture["state"]["right_arm_joint_state"], [0.2] * 6)
        self.assertEqual(actions[-1], state)
        self.assertTrue(all(action["left_arm_joint_state"] == [0.0] * 6 for action in actions))
        self.assertTrue(all(action["right_ee_joint_state"] == [0.8] for action in actions))


class OverlayTest(unittest.TestCase):
    def test_swap_bootstrap_accepts_an_obb_rectangle(self):
        task = TASKS[1]
        source = (PROGRAMS / f"{task}.py").read_text(encoding="utf-8")
        tree = ast.parse(overlay_source(task, source))
        bootstrap_end = next(index for index, node in enumerate(tree.body)
                             if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "GRASP_OPEN")
        bootstrap = ast.Module(body=tree.body[:bootstrap_end + 1], type_ignores=[])
        geom = measured_geom(length=0.11, width=0.07)
        priors = dict(TABLE_Z=0.76, T_TOP=geom["top_z"], T_CENTROID_X=0.0, T_POLY=t_outline(geom).polygon)
        namespace = {"robo": None}
        with patch.object(rsi_tool, "estimate_for_skill", return_value=priors):
            exec(compile(bootstrap, "<rsi-test>", "exec"), namespace)
        self.assertAlmostEqual(namespace["S_STEM"], 0.075 * 0.11)
        self.assertAlmostEqual(namespace["GRASP_OPEN"], (0.07 + 0.031) / 0.109)

    def test_dolls_keep_stock_discovery_and_pick(self):
        task = TASKS[2]
        source = (PROGRAMS / f"{task}.py").read_text(encoding="utf-8")
        overlay = overlay_source(task, source)

        def functions(text):
            return {node.name: ast.dump(node) for node in ast.parse(text).body if isinstance(node, ast.FunctionDef)}

        original, generated = functions(source), functions(overlay)
        for name in ("main", "sweep", "tile_search", "fit_table", "fit_ranks", "rank_dolls", "pick", "oblique"):
            self.assertEqual(original[name], generated[name], name)
        restored = overlay.replace("stock_wrist_segment(robo, safe_segment, p, cam, exp)", "safe_segment(p, cam)")
        self.assertEqual(original["look"], functions(restored)["look"])
        self.assertNotIn("skipping weak RSI doll", overlay)
        self.assertNotIn("[2850, 5950, 10400, 16900, 26300]", overlay)
        self.assertNotIn("[1300, 2700, 4850, 8300, 13900]", overlay)

    def test_stock_wrist_segment_falls_back_only_when_the_top_mask_is_unusable(self):
        primary = SimpleNamespace(found=True, centroid=(30, 40), score=0.9, area_px=1000)
        smaller = SimpleNamespace(found=True, centroid=(30, 41), score=0.8, area_px=800)
        with patch.object(rsi_tool, "near_doll_segment", return_value=smaller) as nearby:
            self.assertIs(stock_wrist_segment(None, lambda *_: primary, "duck", "wrist", (30, 40, 0.25)), primary)
            nearby.assert_not_called()
            primary.centroid = (180, 180)
            self.assertIs(stock_wrist_segment(None, lambda *_: primary, "duck", "wrist", (30, 40, 0.25)), smaller)
            nearby.assert_called_once()

    def test_no_metadata_assignments_survive_in_generated_sources(self):
        for task in TASKS:
            with self.subTest(task=task):
                source = (PROGRAMS / f"{task}.py").read_text(encoding="utf-8")
                overlay = overlay_source(task, source)
                tree = ast.parse(overlay)
                self.assertEqual(overlay.count("estimate_for_skill(robo,"), 1)
                for token in ("label_gt_catalog", "layout_manager", "get_instance_pose", "get_instance_bbox_vertices"):
                    self.assertNotIn(token, overlay)
                if task == TASKS[2]:
                    args = next(node for node in tree.body if isinstance(node, ast.Assign)
                                and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "doll_calibration")
                    self.assertEqual({name.id for name in args.targets[0].elts},
                                     REMOVED[task] - {"TABLE_Z"} | {"GRASP_WIDTH"})
                    self.assertEqual(ast.unparse(args.value.args[0]), "_rsi")
                else:
                    for node in tree.body:
                        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and
                                target.id in REMOVED[task] for target in node.targets):
                            control = ast.unparse(node.targets[0]) in {"S_STEM", "GRASP_OPEN", "Z_GRIP"}
                            self.assertIn("T_" if control else "_rsi", ast.unparse(node.value))


if __name__ == "__main__":
    unittest.main()
