# Closed-Loop Manipulation Workflows

## 1. Inspect Reference & Live Geometry
Review every detail of the prompt to note required placements, sequencing, facing directions, and ending checks. Where preview video exists, inspect it on Turn 1 via `browse_reference_clip` (or scrub with `sample_reference_window`) to examine contact regions, seating depth, and arm coordination. Choose actual arms and coordinates from live calibrated sensing—never copy reference sides or locations directly.

## 2. Measure & Screen Before Moving
Pair `measure_object_multiview`, `intersect_view_rays`, `intersect_pixels_with_plane`, `measure_recess`, and `backproject_pixel_3d` to measure metric 3D targets ahead of moving. If rays diverge or a cavity floor is hidden (`floor_observable == False`), shift a wrist camera via `position_overhead_view` or `aim_wrist_camera` for an unobstructed angle and re-sample. Screen full routes at zero tick cost using `test_arm_reachability`, `validate_waypoints`, `dual_arm_gap_check`, and `render_pose_overlay` (plus `magnify_view_roi` for sub-pixel alignment).

## 3. Act Closed-Loop & Reuse Episode Macros
Group sensing, safety screening, and actuation into compact `run_code` blocks rather than fragmented turns. When sub-steps repeat or involve multiple phases, register them with `register_macro` using explicit geometric arguments and post-step verification (`sense_jaw_gap`, `detect_scene_diff`). Apply `compute_wrist_align_delta` and `uv_offset_to_world_shift` for tight visual-servo refinements.

## 4. Verify Terminal State Prior to Completion
Following the last release and `home_arms` (whenever homing applies), settle contact with `wait(steps=5)`, then call `verify_goal_visual()` to compare live cameras against the clip ending frame and verify every prompt clause. Fix any observed gap, shallow seating, or orientation error prior to calling `complete_episode`.
