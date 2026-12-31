# Preloaded General Robotics SDK Reference

All functions below are preloaded in every `exec` call. Call `describe(fn)` for full signatures.

## 1. Calibrated 3D Perception & Projective Geometry
- `get_observation()` -> live calibrated `Observation` (`arms`, `cameras`, `tick`, `obs_id`, `detailed_instruction`).
- `locate(query, *, camera='head', pixel=None, support_z=None, remember_as=None)` -> metric 3D `ObjectPose` with automatic URDF self-occlusion filtering, multi-view reprojection alignment (`views_confirmed`, `top_z`, `min_z`, `height_m`, `length_m`, `width_m`, `grasp_yaw_deg`, `endpoint_a_xyz`, `endpoint_b_xyz`, `bbox_min_xyz`, `bbox_max_xyz`).
- `locate_all(query, *, camera='head', support_z=None, min_score=0.35, max_instances=8, annotate=True, remember_prefix=None)` -> measure all visible matching instances left-to-right and emit a numbered visual overlay (`#0, #1, ...`).
- `outline_landmarks(query, *, camera='head', pixel=None, plane_z=None, max_corners=8, inset_m=0.02, union_masks=False, annotate=True, remember_prefix=None)` -> planar outline of a flat or sheet-like object on the support plane: dominant convex `corners` (each with `xyz`, `pixel`, `interior_angle_deg`, `heading_from_centroid_deg`, and an `inset_xyz` pinch point `inset_m` inside the corner with `inset_in_mask`), 8 directional `extremes`, `oriented_box`, `centroid_xyz` and `solidity`; overlay marks corners `c0, c1, ...` in red and inset points in green.
- `stereo_locate(query, *, camera=None, pixel=None, support_z=None, remember_as=None)` -> multi-view stereo-refined 3D `ObjectPose`.
- `measure_point_3d(camera, pixel, *, z=None, pair=None, use_depth=True, remember_as=None)` -> single-point 3D surface measurement via two-camera `pair=` triangulation, explicit plane `z=`, or automatic Jacobian-warped multi-view stereo + calibrated depth with self-occlusion check (`on_robot`) and `mm_per_px`.
- `pixel_shift_to_world_delta(camera, from_pixel, to_pixel, *, plane_z=None, depth_m=None)` -> convert an observed 2D pixel misalignment between a held tip/spout and a target opening into a sub-millimeter 3D world correction (0 ticks visual servoing).
- `find_clear_surface(*, near_xyz=None, radius_m=0.055, camera='head')` -> locate a flat, clutter-free tabletop placement/staging spot from calibrated scene depth minus URDF self-occlusion (0 ticks).
- `scene_change_report(obs_before, *, camera='head', threshold=18.0)` -> pure-RGB robot-masked change detection verifying whether a push/slide/actuation physically moved the scene (0 ticks).
- `triangulate(views, *, remember_as=None)` -> exact 3D intersection of 2+ `(camera, [u, v])` or `(obs, camera, [u, v])` rays with `ray_gap_mm` and `ray_angle_deg`.
- `triangulate_landmarks(features, *, remember_prefix=None)` -> batch multi-view triangulation of named landmarks.
- `triangulate_line_axis(view1, view2)` -> reconstruct a 3D rod/shaft axis from two viewing planes `(obs, cam, px_a, px_b)`.
- `ray_plane_points(obs, camera, pixels, plane_point=None, plane_normal=(0,0,1), *, plane_z=None)` -> intersect 1 or N native `[u, v]` pixels with a world plane (`plane_z` defaults to online-calibrated `SUPPORT_Z`).
- `slot_from_pixels(obs, camera, endpoint_pixels, surface_z)` -> linear opening center, length, directed heading, and perpendicular grasp yaw.
- `endpoint_on_line_ray(obs, camera, pixel, line_anchor_xyz, line_unit_axis)` -> intersect a camera ray with a known 3D line.
- `project_world_point(camera, xyz, obs=None)` -> project world XYZ into native `[u, v]` pixels and optical depth.
- `inspect_cavity(query, *, camera='head', pixel=None, support_z=None)` -> general recess/opening geometry (`kind`, `center_xyz`, `rim_z`, `floor_z`, `floor_observable`, `depth_m`, `wall_thickness_m`, `inner_length_m`, `inner_width_m`, `inner_radius_m`, `long_axis_deg`).
- `preview_plan(arm, xyz, *, yaw=None, pitch=90, roll=0, quaternion=None, frame='grasp', camera='head', opening_m=0.06)` -> zero-action 3D->2D dual-fingertip overlay (`camera='all'` renders all live views).
- `annotate_views(world_points, *, cameras=('head','left_wrist','right_wrist'), arm=None, gripper_xyz=None, yaw=None, pitch=90, roll=0, opening_m=0.06)` -> project labeled 3D world targets and optional gripper pose across cameras (0 ticks).
- `zoom_view(camera, crop_xyxy, *, zoom=4, grid_step=20, world_points=None)` -> magnified crop with native `[u, v]` pixel coordinate grid and optional 3D world-point markers.

## 2. Rigid-Body SO(3) & Kinematic Pre-Checks (0 action ticks)
- `gripper_rotation(yaw, pitch=90, roll=0)` / `quat_from_ypr(yaw, pitch=90, roll=0)` / `axis_rotation(axis, angle_deg)`.
- `frame_from_landmarks(origin_xyz, x_point_xyz, xy_plane_point_xyz)` -> orthonormal 3D object frame.
- `solve_rigid_pose(arm, cur_xyz, cur_rot, tgt_xyz, tgt_rot, *, frame='grasp')` (alias `anchor_rigid_target`) -> exact arm pose preserving rigid grasp during 3D reorientation.
- `check_reach(xyz, *, yaw=None, pitch=90, roll=0, quaternion=None, frame='grasp', arms=('left','right'))` -> IK feasibility + joint travel.
- `preflight_route(arm, points, *, yaw=None, yaws=None, pitch=90, roll=0, quaternion=None, frame='grasp')` -> whole-route IK check selecting minimum-travel yaw.
- `inter_arm_clearance(q_left=None, q_right=None)` -> signed 6-link bimanual capsule clearance (negative = collision).
- `observer_view_candidates(arm, target_xyz, *, distances_m=..., pitches_deg=..., azimuths_deg=...)` -> collision-free wrist camera poses aimed at target.

## 3. Core Motion, Grasp, Transfer & Homing
- `move_to(arm, xyz, *, yaw=None, pitch=90, roll=0, quaternion=None, frame='grasp', path='auto', final=False, guard_drop=True, avoid_obstacles=True, slow_mode=False, allow_contact=False, allow_yaw_flip=True, step_m=None, settle_ticks=None)` -> closed-loop move with carried-object obstacle arching, open-jaw 180-deg symmetry, explicit dynamic step/speed control (`step_m`), and `lag_vector_mm`/`resistance_axis`/`peak_speed_mps` telemetry.
- `both(left_spec, right_spec, *, final=False, allow_contact=False, settle_ticks=None)` -> atomic time-synchronized collision-checked dual-arm motion and/or simultaneous gripper actuation (per-spec `xyz`, optional `step_m`/`slow_mode`/`allow_contact`, and optional `gripper` in `0..1`/`'open'`/`'close'`).
- `set_gripper(arm, value, *, settle_steps=4)` / `set_grippers(values, *, settle_steps=4)` / `wait(ticks=5)` / `arm_status(arm)` / `proprio()` / `get_initial_origin()`.
- `look_down(arm, target_xyz, *, height_above_m=0.22)` / `observe(arm, target_xyz, *, distance_m=0.22, pitch=65)`.
- `pick(arm, xyz, *, yaw=0, pitch=90, roll=0, quaternion=None, hover_m=0.08, lift_m=0.08)`.
- `thin_wall_pick(arm, center_xyz, radius_m, *, rim_z=None, azimuth_deg=None, grasp_depth_m=0.015)` (alias `rim_wall_pick`) -> radial rim grasp on thin-walled hollow objects.
- `place(arm, xyz, *, yaw=None, pitch=90, roll=0, quaternion=None, hover_m=0.08, retreat_m=0.08)`.
- `handover(donor_arm, receiver_arm, transfer_xyz, *, donor_yaw=None, receiver_yaw=None, approach_standoff_m=0.07)` -> bimanual mid-air transfer with receiver hold check.
- `release_supported(arm, *, probe_support=True, probe_dz_m=0.026, micro_open_delta=0.12, withdraw_m=0.04, camera='head')` -> tactile-and-visual stability-verified release: probes downward load transfer (`z_from_below`) BEFORE opening so missed suspensions abort cleanly while still holding (`not_supported`, `released_supported`, `slipped_reclamped`, or `support_unverified`). `not_supported` with `lifted_back=False` means the jaws were forced open (`jaw_spread`) while descending, i.e. the held object is pressed onto something below; the arm stays there still clamped instead of lifting the object back off its seat.
- `retract_along_tool(arm, distance_m=0.04)` (alias `retreat_reverse_tool`) -> axial withdrawal along `-tool_x`.
- `return_home(*, arms=('left','right'), open_grippers=False, clear_lift_m=0.06)` -> concurrent safe homing to `t=0` poses.

## 4. Parameterized Contact, Threading, Rotation, Pouring & Tracking
- `advance_until(arm, axis, max_distance_m, *, step_m=0.006)` -> incremental guarded motion stopping cleanly on contact.
- `guarded_insert(arm, entry_xyz, *, axis=(0,0,-1), depth_m=0.025, step_m=0.005, search_radius_m=0.0)` (alias `compliant_insert`) -> coaxial insertion with optional radial search.
- `dither_insert(arm, axis, depth_m, *, max_offset_m=0.0045, retract_m=0.004, max_attempts=6)` -> in-place chamfer-guided micro-dithered axial insertion from current pose when tight tolerances catch on a rim/edge.
- `axial_thread_plan(grasp_xyz, aperture_xyz, shaft_tip_xyz, shaft_root_xyz, *, standoff_m=0.025, depth_m=None, depth_fraction=0.85, withdrawal_m=0.04)` -> coaxial standoff, full-depth seating, and withdrawal targets.
- `axial_rotate_step(arm, center_xyz, *, axis=(0,0,1), step_deg=90, strokes=2)` -> multi-stroke coaxial rotation with re-indexing.
- `pivot_pour(arm, mouth_xyz, receiver_xyz, *, tilt_angles_deg=None, max_tilt_deg=135, num_stages=4, dwell_ticks=6, clearance_z_m=0.05)` -> upright-first, fine arc-tracked mouth-pinned staged tilt with gentle return.
- `push_planar(arm, start_xyz, end_xyz, *, yaw=None, pitch=90, approach_standoff_m=0.04, lift_m=0.06, slow_mode=True)` -> closed-jaw low-Z planar pushing to slide or straighten wide flat-bottomed objects/containers without lifting or tipping.
- `rotate_planar(center_xyz, angle_deg, *, radius_m=0.095, contact_z=None, lift_m=0.08, step_deg=30.0, pitch=90)` -> bimanual opposite-side closed-jaw torque couple rotating wide flat-bottomed tabletop containers/objects in-place without lifting or thin-wall slip (`+deg` CCW, `-deg` CW).
- `dynamic_strike(arm, target_xyz, *, approach_height_m=0.055, overtravel_m=0.008, retract_height_m=0.055, axis=(0,0,-1), strike_step_m=0.048, yaw=None, pitch=90, roll=0, quaternion=None, frame='grasp')` -> single unthrottled impact stroke along `axis` with `peak_speed_mps` telemetry, followed by an immediate retract along the same axis.
- `kinematic_track(samples, *, lead_ticks=0, closing_latency_ticks=4)` / `wait_for_intercept(target_ticks)` -> linear velocity estimation and intercept prediction for moving targets.

## 5. Memory, Budget, Skills & Visual Goal Verification
- `remember(name, xyz)` / `budget_panel()` / `set_return_required(bool)` / `subgoal_done(name)` / `checkpoint(name, kind, ...)`.
- `run_skill(name, *args, **kwargs)` -> invoke an episode-synthesized skill or preloaded primitive.
- `compare_with_demo_goal(focus_camera='head', crop_xyxy=None)` -> side-by-side live view vs official demo terminal goal frame (with single/dual-assembly zoomed ROI).
- `compare_with_demo_frame(pct=50.0, *, focus_camera='head', episode_idx=0)` -> compare live state against any intermediate milestone frame (`0..100%`) of the official demo (0 ticks).
