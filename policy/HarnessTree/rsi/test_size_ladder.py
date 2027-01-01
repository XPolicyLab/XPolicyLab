"""Test the scene-only inversion with synthetic measurements."""

import re
import unittest
from pathlib import Path

from .size_ladder import DollMeas, invert_size_ladder


class SizeLadderTest(unittest.TestCase):
    def test_trusted_height_precedes_oblique_and_area(self):
        heights = [0.096, 0.044, 0.121, 0.063, 0.077]
        ladder = invert_size_ladder([DollMeas(height_m=height, views=2, match=0.91,
                                              obl_bh_px=index + 40, sam_area=index + 400)
                                     for index, height in enumerate(heights)])
        self.assertEqual(ladder.order, [1, 3, 4, 0, 2])
        self.assertEqual(ladder.heights_m, sorted(heights))
        self.assertEqual(ladder.cue, "height_m")

    def test_shuffled_areas_recover_linear_scale_and_metric_width(self):
        ladder = invert_size_ladder([DollMeas(sam_area=400), DollMeas(sam_area=25),
                                     DollMeas(sam_area=625), DollMeas(sam_area=100, width_m=0.06),
                                     DollMeas(sam_area=225)])
        self.assertEqual(ladder.order, [1, 3, 4, 0, 2])
        self.assertEqual(ladder.area_ratio, [1, 4, 9, 16, 25])
        self.assertEqual(ladder.heights_m, [1, 2, 3, 4, 5])
        self.assertEqual(ladder.height_scale, "relative")
        self.assertEqual(ladder.footprint_scale, "metric")
        for actual, expected in zip(ladder.grasp_width, [0.03, 0.06, 0.09, 0.12, 0.15]):
            self.assertAlmostEqual(actual, expected)

    def test_oblique_precedes_area_and_weak_height_anchors_a_single_scale(self):
        ladder = invert_size_ladder([DollMeas(obl_bh_px=span, sam_area=1000 - span,
                                              height_m=0.09 if span == 90 else None)
                                     for span in (90, 30, 150, 120, 60)])
        self.assertEqual(ladder.order, [1, 4, 0, 3, 2])
        self.assertEqual(ladder.cue, "obl_bh_px")
        self.assertEqual(ladder.obl_bh, [30, 60, 90, 120, 150])
        self.assertEqual(ladder.height_scale, "metric")
        self.assertEqual(ladder.footprint_scale, "height_proxy")
        self.assertAlmostEqual(ladder.heights_m[0], 0.03)
        self.assertAlmostEqual(ladder.heights_m[-1], 0.15)

    def test_extra_candidate_is_dropped_by_evidence_and_tied_cue_is_skipped(self):
        estimates = [DollMeas(sam_area=area, height_m=0.08, views=2, match=0.9, score=0.8)
                     for area in (9, 1, 25, 4, 16)]
        ladder = invert_size_ladder([DollMeas(sam_area=100, score=0.99), *estimates])
        self.assertEqual(ladder.order, [2, 4, 1, 5, 3])
        self.assertEqual(ladder.cue, "sam_area")
        self.assertEqual(ladder.heights_m, sorted(set(ladder.heights_m)))

    def test_weak_topdown_heights_do_not_become_metric_under_area_cue(self):
        ladder = invert_size_ladder([
            DollMeas(sam_area=area, height_m=0.03 * size, views=1, match=0.4)
            for area, size in ((25, 1), (100, 2), (225, 3), (400, 4), (625, 5))
        ])
        self.assertEqual(ladder.cue, "sam_area")
        self.assertEqual(ladder.height_scale, "relative")
        self.assertEqual(ladder.heights_m, [1, 2, 3, 4, 5])

    def test_missing_and_tied_measurements_do_not_invent_ranks(self):
        with self.assertRaisesRegex(ValueError, "expected 5"):
            invert_size_ladder([DollMeas(sam_area=100)] * 4)
        with self.assertRaisesRegex(ValueError, "strictly ordered"):
            invert_size_ladder([DollMeas(sam_area=100)] * 5)
        ladder = invert_size_ladder([DollMeas(sam_area=area) for area in (1, 4, 9, 16, 25)])
        self.assertEqual(ladder.footprint_scale, "relative")
        self.assertEqual(ladder.hx, [0.5, 1, 1.5, 2, 2.5])

    def test_skill_has_no_asset_or_ground_truth_references(self):
        source = Path(__file__).with_name("size_ladder.py").read_text(encoding="utf-8")
        forbidden = ("HEIGHTS", "AREA_RATIO", "TABLES", "OBL_BH", "label_gt_catalog", "layout_manager",
                     "get_instance_pose", "get_instance_bbox_vertices", "asset_meta", "sim_gt")
        self.assertIsNone(re.search(r"\b(?:" + "|".join(forbidden) + r")\b", source))


if __name__ == "__main__":
    unittest.main()
