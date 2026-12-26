# Physical Failure Recovery Guide

Do not rerun a failing step with unchanged parameters. Trace the cause from updated frames, `sense_jaw_gap`, `resistance_axis`, and `lag_vector_mm`:

| Symptom | Likely Root Cause | Recovery Procedure |
| --- | --- | --- |
| Missed pickup or slip while lifting | Depth error, occluded view, or asymmetric pinch | Position a wrist overhead (`position_overhead_view`), re-measure with multi-view `intersect_view_rays`, `backproject_pixel_3d`, or `segment_color_region`, verify pose fit via `render_pose_overlay`, and pinch opposing solid walls. |
| `blocked` reported during mating or placement | Lateral drift or tilt hitting a lip, wall, or rim | Withdraw along the tool axis (`pull_back_tool`), re-sample both held edge and slot from an angled view (`aim_wrist_camera`), apply `uv_offset_to_world_shift`, then retry via `mate_with_force_check` or `seat_with_wiggle`. |
| IK rejection or `path_blocked` | Reach ceiling, joint bound, or arm-to-arm interference | Suggest alternatives via `suggest_reachable_poses` or check `test_arm_reachability` for alternate wrist angles, verify `dual_arm_gap_check`, shift the companion arm aside, elevate transit height, or hand across using `transfer_bimanual`. |
| `safe_contact_release` flags `support_unverified`, `not_supported`, or `slipped_reclamped` | Hidden grasp region, absent downward reaction, or slip | Shift viewpoint or press gently further down onto support before opening again. When `not_supported` yields `lifted_back=False`, contact pressure spread the jaws—hold still instead of lifting upward. |
| Remaining discrepancy in `verify_goal_visual()` | Shallow seating, rotated heading, short travel, or unlatched part | Measure the residual error via `backproject_pixel_3d`, `detect_scene_diff`, or `magnify_view_roi`, perform one targeted fix, wait via `wait(steps=5)`, and re-verify prior to calling `complete_episode`. |
