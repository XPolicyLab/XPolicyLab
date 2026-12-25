# Preloaded SDK Callable Reference

Every entry below is preloaded into every `run_code` scope (80 callables plus the calibrated `SURFACE_Z` scalar). Call `inspect_op_doc(op_ref)` to inspect full docstrings.

## 1. Observation, Telemetry & Execution Control
- `get_obs()` -> return `Observation` dataclass (not a dict): `.tick`, `.obs_id`, `.arms['left'|'right']` (`.ee_pose`, `.joints`, `.gripper_command`, `.gripper_opening`), `.cameras['head'|'left_wrist'|'right_wrist']` (`.rgb`, `.intrinsics`, `.extrinsics`, `.depth`, `.shape`), `.detailed_instruction`.
- `query_arm_pose(side)` -> return flange pose, grasp XYZ, joint angles, and calibrated holding status for one arm.
- `read_robot_telemetry()` -> return tick, obs_id, calibrated support height, and paired arm state snapshots.
- `fetch_start_poses()` -> return episode-start flange poses `[x, y, z, qw, qx, qy, qz]` for the left and right arms.
- `wait(steps=5)` -> hold locked joint setpoints for `steps` control cycles and report scene motion MAD.
- `command_jaw(side, opening, *, settle_cycles=4, tag='command_jaw')` -> command one gripper opening (`0.0` closed to `1.0` open or semantic string).
- `command_both_jaws(openings, *, settle_cycles=4, tag='command_both_jaws')` -> command left and right gripper openings synchronously.

## 2. Core Motion, Grasp, Transfer & Homing
- `move_to(side, pos_m, *, yaw_deg=None, pitch_deg=90.0, roll_deg=0.0, quat_wxyz=None, ref_frame='grasp', route='auto', is_final=False, drop_check=True, dodge_obstacles=True, slow=False, permit_touch=False, permit_yaw_flip=True, step_len_m=None, settle_cycles=None, tag='move_to')` -> closed-loop single-arm move with obstacle arching, step control, and contact-lag diagnostics.
- `drive_dual_arms(left_cmd=None, right_cmd=None, *, is_final=False, permit_touch=False, settle_cycles=None, tag='drive_dual_arms')` -> synchronized collision-checked dual-arm motion and/or simultaneous gripper actuation (`left_cmd`/`right_cmd` accept `pos_m`, `yaw_deg`, `pitch_deg`, `roll_deg`, `quat_wxyz`, `ref_frame`, `route`, `step_len_m`, `slow`, `permit_touch`, `jaw`, `settle_cycles`).
- `position_overhead_view(side, focus_m, *, altitude_m=0.22, yaw_deg=0.0, pitch_deg=85.0)` -> place an arm wrist camera above `focus_m` for top-down viewing.
- `aim_wrist_camera(side, focus_m, *, standoff_m=0.22, pitch_deg=65.0, yaw_deg=None)` -> move an arm wrist camera to a reachable vantage aimed at `focus_m`.
- `grasp_and_lift(side, pos_m, *, yaw_deg=0.0, pitch_deg=90.0, roll_deg=0.0, quat_wxyz=None, pre_height_m=0.08, lift_height_m=0.08, pre_open=1.0, grip_close=0.0, settle_cycles=5, tag='grasp_and_lift')` -> open, hover, linear descent, close, and guarded lift sequence.
- `pinch_vessel_rim(side, center_m, rim_radius_m, *, lip_z_m=None, bearing_deg=None, bite_depth_m=0.015, pre_height_m=0.07, lift_height_m=0.08, pitch_deg=90.0, tag='pinch_vessel_rim')` -> radial perimeter grasp on a thin-walled hollow object at the lowest-travel reachable azimuth.
- `lower_and_release(side, pos_m, *, yaw_deg=None, pitch_deg=90.0, roll_deg=0.0, quat_wxyz=None, pre_height_m=0.08, depart_height_m=0.08, release_open=1.0, settle_cycles=5, tag='lower_and_release')` -> hover, contact-permitted descent, open, settle, and vertical retreat.
  - Before initial vertical or slot insertion of visually asymmetric or hinged objects, verify visible feature polarity (which edge or side faces up or forward) against the reference ending frame.
- `transfer_bimanual(src_side, dst_side, meet_m, *, src_yaw_deg=None, src_pitch_deg=0.0, src_roll_deg=0.0, dst_yaw_deg=None, dst_pitch_deg=0.0, dst_roll_deg=90.0, standoff_m=0.07, tag='transfer_bimanual')` -> mid-air dual-arm handoff verifying receiver grasp before releasing donor.
- `safe_contact_release(side, *, check_support=True, test_drop_m=0.026, test_step_m=0.007, crack_delta=0.12, roi_mad_limit=25.0, pullback_m=0.04, settle_cycles=4, view='head', tag='safe_contact_release')` -> probe downward support force and visual stability prior to releasing jaws; aborts clamped if unsupported, or holds still with `lifted_back=False` when jaw spread indicates compression.
  - `released_supported` only confirms downward contact reaction, not full seating inside a cavity: when an opening is narrower than an object's long axis, lowering it flat still bridges the rim—tilt the long axis along the cavity depth axis so one end enters first. Before subsequent steps obscure the opening, verify each placed item against the empty opening's measured `rim_z` and overhead views: seated items sit compactly inside the opening with their 3D center near or below `rim_z`; if an item remains perched above `rim_z`, gently press or roll one end down or re-orient it into the cavity.
  - A failed probe may lift a still-gripped object. If even a brief lift would violate an explicit task-order constraint, consider `check_support=False` after independently confirming support.
- `pull_back_tool(side, pullback_m=0.04, *, route='line', min_gap_m=None, tag='pull_back_tool')` -> pull back along `-tool_x` with shorter-step and vertical lift fallbacks.
- `seat_with_wiggle(side, drive_dir, travel_m, *, wiggle_r_m=0.0045, backoff_m=0.004, try_limit=6, is_final=False, tag='seat_with_wiggle')` -> coaxial insertion using micro-lateral offsets when tight margins snag on an edge.
- `home_arms(*, sides=('left', 'right'), release_jaws=False, lift_margin_m=0.06, tag='home_arms')` -> clear-lift and concurrently return specified arm(s) to episode-start poses.

## 3. Contact, Insertion, Torque, Pouring & Tracking
- `probe_until_contact(side, dir_vec, max_travel_m, *, step_len_m=0.006, ref_frame='flange', tag='probe_until_contact')` -> advance incrementally along unit `dir_vec` until physical resistance stops progress.
  - When pressing a mechanical lever or slider to full travel, advance until clear hard-stop resistance (`resistance_axis`) and verify full travel against the reference ending frame rather than stopping early on minor mid-travel drag.
- `mate_with_force_check(side, entry_m, *, drive_dir=(0.0, 0.0, -1.0), travel_m=0.025, step_len_m=0.005, hex_radius_m=0.0, ref_frame='grasp', quat_wxyz=None, yaw_deg=None, pitch_deg=90.0, roll_deg=0.0, tag='mate_with_force_check')` -> coaxial insertion to explicit depth with optional hexagonal lateral search.
- `compute_rod_threading_path(grip_m, hole_m, rod_tip_m, rod_base_m, *, approach_m=0.025, insert_len_m=None, insert_ratio=0.85, exit_m=0.04, tool_rot_3x3=None)` -> compute standoff, seating, and withdrawal grasp points for sliding an opening over a rod.
- `ratchet_twist_axis(side, pivot_m, *, spin_axis=(0.0, 0.0, 1.0), turn_deg=90.0, cycles=2, lift_clear_m=0.03, pitch_deg=90.0, start_yaw_deg=0.0, tag='ratchet_twist_axis')` -> repeat grasp-turn-release-reindex strokes around `spin_axis`.
- `pour_around_spout(side, spout_m, bowl_m, *, tilt_schedule_deg=None, peak_tilt_deg=135.0, stage_count=4, hold_steps=6, z_margin_m=0.05, tilt_axis_world=None, level_back=True, tag='pour_around_spout')` -> center upright over receiver then execute fine arc-tracked tilts around the pouring lip.
- `sweep_on_surface(side, from_m, to_m, *, yaw_deg=None, pitch_deg=90.0, backoff_m=0.04, clear_z_m=0.06, slow=True, tag='sweep_on_surface')` -> push flat-based objects horizontally across the support plane with closed jaws.
- `turn_flat_bimanual(center_m, delta_deg, *, ring_radius_m=0.095, surface_z_m=None, clear_z_m=0.08, arc_cap_deg=30.0, pitch_deg=90.0, tag='turn_flat_bimanual')` -> synchronized opposing dual-arm arc couple turning wide flat-based objects in place (`+` CCW, `-` CW).
- `strike_dynamic(side, impact_m, *, windup_m=0.055, follow_through_m=0.008, rebound_m=0.055, strike_dir=(0.0, 0.0, -1.0), stride_m=0.048, yaw_deg=None, pitch_deg=90.0, roll_deg=0.0, quat_wxyz=None, ref_frame='grasp', capture_contact_obs=False, tag='strike_dynamic')` -> single unthrottled impact stroke along `strike_dir` with immediate pullback, speed readout, and optional bottom-of-stroke snapshot.
  - For tasks requiring a distinct impact, call `strike_dynamic(..., capture_contact_obs=True)` instead of substituting slow or small-step `move_to` moves to pause at contact; a slow press may reach the target position without producing an effective impact.
  - `contact_xyz` is the gripper grasp point, and `struck` alone does not confirm target contact. For a held tool, account for the measured tip offset and inspect the returned `contact_snapshot` (captured at `contact_tick` before pullback), `peak_speed_mps`, and `lift_m` to verify landing and correct tip slip.
- `wam_propose(task_hint='', *, sides=None, horizon=8, envelope_r_m=None, lift_cap_m=None, focus_xyz=None)` -> 0-tick dry-run kinematic/clearance screening over a short 4D-WAM joint action proposal (returns `valid_steps`, `pred_arm_disp_mm`, `vetoed`, `veto_reason`).
- `wam_act(task_hint='', *, sides=None, horizon=8, permit_open=False, envelope_r_m=None, lift_cap_m=None, focus_xyz=None)` -> execute one short 4D-WAM sequence with per-step live re-screening, idle-arm lock, slip/stall abort, and unconditional re-anchoring.
- `predict_linear_motion(timed_points, *, lookahead_steps=0.0, grip_delay_steps=4.0)` -> fit constant-velocity motion from `(tick, xyz)` samples and forecast intercept position.
- `pause_until_step(goal_step, *, cap_steps=80)` -> hold current poses until simulation tick reaches `round(goal_step)`.

## 4. Calibrated 3D Perception & Overlays (0 ticks)
- `find_object_3d(prompt, *, view='head', uv_px=None, surface_z_m=None, save_key=None)` -> metric 3D localization with robot self-mask exclusion and multi-view alignment.
- `detect_all_3d(prompt=None, *, view='head', surface_z_m=None, score_min=0.35, max_hits=8, draw_overlay=True, key_prefix=None)` -> localize all visible instances left-to-right with numbered overlay markers.
- `measure_object_multiview(prompt, *, view=None, uv_px=None, surface_z_m=None, save_key=None)` -> multi-view stereo-refined 3D pose estimation.
- `extract_planar_corners(prompt, *, view='head', uv_px=None, z_plane_m=None, corner_cap=8, margin_in_m=0.02, score_min=0.35, merge_masks=False, draw_overlay=True, key_prefix=None)` -> extract convex corners, inset pinch points, directional extremes, and oriented box on the support plane.
- `find_free_spot(*, anchor_m=None, clearance_r_m=0.055, view='head')` -> find a flat, unobstructed placement location on the calibrated support surface.
- `intersect_view_rays(ray_obs=None, *, view_pairs=None, save_key=None)` -> least-squares 3D intersection of two or more calibrated `(camera, [u, v])` rays.
- `measure_recess(prompt, *, view='head', uv_px=None, surface_z_m=None)` -> estimate opening rim height, inner dimensions, floor observability, and recess depth.
  - For multi-slot recessed containers, record an individual opening's `rim_z` and opening diameter before loading and use that `rim_z` as the absolute height reference to verify each placed item actually settled inside its cavity rather than bridging across the rim.
- `render_pose_overlay(side, pos_m, *, yaw_deg=None, pitch_deg=90.0, roll_deg=0.0, quat_wxyz=None, ref_frame='grasp', view='head', jaw_span_m=0.06)` -> project a planned dual-finger pose onto live RGB without moving.
- `draw_world_markers(markers_3d, *, views=('head', 'left_wrist', 'right_wrist'), side=None, tcp_pos_m=None, yaw_deg=None, pitch_deg=90.0, roll_deg=0.0, jaw_span_m=0.06)` -> project labeled 3D points and an optional candidate pose across multiple cameras.
- `magnify_view_roi(view, roi_box, *, scale=4, tick_spacing=20, markers_3d=None)` -> render a magnified sub-image with native `[u, v]` grid ticks and optional projected 3D points.

## 5. Projective Geometry, SO(3) Math & Kinematic Checks (0 ticks)
- `unproject_pixel_ray(snapshot, view, uv_px)` -> return world ray `(origin, unit_dir)` for native pixel `[u, v]`.
- `intersect_pixels_with_plane(snapshot=None, view=None, uv_list=None, plane_origin_m=None, plane_nrm=(0.0, 0.0, 1.0), *, z_height_m=None, with_valid_mask=False)` -> intersect one or more pixel rays with an explicit or calibrated world plane.
- `world_point_to_uv(view, pos_m, snapshot=None)` -> project a world 3D coordinate to native `[u, v]` pixels and optical depth.
- `triangulate_named_points(named_rays, *, key_prefix=None)` -> triangulate a dictionary of named multi-view pixel sets in one call.
- `fit_axis_3d(cam_a_seg, cam_b_seg)` -> intersect two viewing planes `(obs, cam, px_a, px_b)` to recover a 3D rod centerline and endpoints.
- `measure_slot_from_uv(snapshot, view, end_uv_pair, z_height_m)` -> compute center, span, heading, and perpendicular grasp yaw from two slot endpoint pixels.
- `closest_point_ray_to_line(snapshot, view, uv_px, line_origin_m, line_dir_vec)` -> intersect a camera ray with a known 3D line at closest approach.
- `backproject_pixel_3d(view, uv_px, *, z_height_m=None, stereo_pair=None, allow_depth=True, save_key=None, snapshot=None)` -> single-point 3D measurement via two-camera pairing, plane height `z_height_m`, or stereo-plus-depth fusion with robot overlap checks.
- `uv_offset_to_world_shift(view, src_uv, dst_uv, *, z_height_m=None, fixed_depth_m=None, snapshot=None)` -> convert a 2D pixel misalignment into a 3D world correction vector.
- `detect_scene_diff(prev_snapshot, *, view='head', diff_thresh=18.0, curr_snapshot=None)` -> robot-masked RGB change report verifying physical displacement between observations.
- `euler_deg_to_rotmat(yaw_deg, pitch_deg=90.0, roll_deg=0.0)` -> compute 3x3 flange rotation matrix from `(yaw_deg, pitch_deg, roll_deg)` degrees.
- `euler_deg_to_quat(yaw_deg=0.0, pitch_deg=90.0, roll_deg=0.0)` -> convert `(yaw_deg, pitch_deg, roll_deg)` degrees into unit `[w, x, y, z]` quaternion.
- `rodrigues_deg_matrix(rot_axis, angle_deg)` -> compute 3x3 rotation matrix around `rot_axis` by `angle_deg` degrees.
- `build_object_frame(origin_m, x_ref_m, plane_ref_m)` -> build a right-handed orthonormal frame from three non-collinear 3D points.
- `compute_rigid_reorient(side, src_pos_m, src_rot_3x3, dst_pos_m, dst_rot_3x3, *, ref_frame='grasp')` -> solve required arm pose keeping a held feature rigidly attached during 3D reorientation.
- `test_arm_reachability(pos_m, *, yaw_deg=None, pitch_deg=90.0, roll_deg=0.0, quat_wxyz=None, ref_frame='grasp', sides=('left', 'right'))` -> check IK feasibility and joint travel cost without moving.
- `validate_waypoints(side, waypoints_m, *, yaw_deg=None, candidate_yaws_deg=None, pitch_deg=90.0, roll_deg=0.0, quat_wxyz=None, ref_frame='grasp')` -> screen an entire waypoint sequence across candidate yaws for IK and obstacle clearance.
- `dual_arm_gap_check(left_q=None, right_q=None)` -> compute signed minimum capsule separation between the left and right arm chains.
- `sample_view_poses(side, focus_m, *, radii_m=(0.18, 0.24, 0.30), pitch_grid_deg=(45.0, 65.0, 85.0), yaw_grid_deg=(-45.0, 0.0, 45.0, -90.0, 90.0))` -> rank collision-free wrist camera vantages aimed at `focus_m`.

## 6. Visual Servoing, Classical CV & IK Alternatives (0 ticks)
- `sense_jaw_gap(side)` -> measure live jaw spacing in mm from wrist RGB via CAD finger silhouette profiles (robust to single-finger occlusion).
- `segment_color_region(view, seed_px, lab_tol=20.0, *, roi_box=None)` -> bilateral CIELAB region grow around `seed_px` with distance-transform neck splitting.
- `segment_box_fg(view, roi_box, *, num_iters=5)` -> foreground extraction inside `[x0, y0, x1, y1]` using GrabCut.
- `match_template_patch(view, patch_rgb, *, center_px=None, search_r_px=120, scale_grid=(1.0,), score_min=0.55)` -> multi-scale normalized cross-correlation template search returning peak pixel and score.
- `reconstruct_visual_hull(view_masks, *, voxel_mm=5.0, z_lo_m=None, z_hi_m=None)` -> carve a 3D voxel envelope from two or more calibrated `(camera, mask_or_region)` silhouettes.
- `compute_wrist_align_delta(side, pixel_or_blob, z_height_m=None)` -> calculate horizontal XY translation centering the wrist grasp midpoint over a pixel or region centroid.
- `suggest_reachable_poses(side, pos_m, *, yaw_deg=0.0, pitch_deg=90.0, roll_deg=0.0)` -> search neighboring pitch and yaw offsets to propose up to three reachable IK alternatives.

## 7. Memory, Pacing, Macros & Verification
- `store_spatial_note(key, pos_m, *, category='point', extra=None)` -> save a measured 3D point or pose inside episode-local memory.
- `get_pace_status()` -> report current tick, origin distance, homing status, and soft pacing guidance.
- `configure_end_homing(enabled=True)` -> declare whether returning arms to episode-start poses is required before completion.
- `mark_stage_done(stage_label)` -> record completion of a logical manipulation stage in the episode stage tracker.
- `assert_milestone(tag, check_kind='mark', **kwargs)` -> run an in-program assertion (`mark`, `native_reserve`, `pose`) aborting on failure (accepts `side`, `pos_m`, `tol_m`, `ref_frame`, `min_steps`).
- `bind_object(entity_id, det_record)` -> explicitly append a single `find_object_3d`, `measure_object_multiview`, or `detect_all_3d` instance snapshot under episode-local `entity_id` (reads `object_pose["center_xyz"]`; never mutates obstacle boxes).
- `object_history(entity_id, max_entries=4)` -> return detached copies of up to `max_entries` latest snapshots for `entity_id`, ordered oldest to newest (returns empty history without creating entries for unknown IDs).
- `query_obstacle_boxes()` -> summarize currently tracked 3D obstacles in the World4D state.
- `invoke_macro(routine_name, *args, **kwargs)` -> invoke an episode-registered macro or preloaded primitive by name.
- `inspect_op_doc(op_ref=None)` -> inspect signatures and docstrings for any callable or list all 80 ops.

Cross-observation binding example (choose the matching index from the live annotated image between calls; indices can shift):
```python
first = detect_all_3d("target container")
bind_object("item_A", first["instances"][0])
later = detect_all_3d("target container")
# After confirming visually that instance 2 is still item_A:
bind_object("item_A", later["instances"][2])
print(object_history("item_A"))
```
- `read_ops_guide(section='reference')` -> read `contract`, `reference`, `workflows`, or `recovery` guides.
- `verify_goal_visual(primary_view='head', roi_box=None)` -> generate a side-by-side comparison against the reference clip terminal frame (0 ticks).
- `compare_reference_frame(progress_pct=50.0, *, primary_view='head', clip_index=0)` -> compare live imagery against a percentage milestone frame from the reference clip (0 ticks).
