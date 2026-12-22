---
name: robodojo-twin
description: Localize, preview and verify.
---

# RoboDojo digital twin

The Twin tracks objects by persistent `uid` using RGB and robot state. Labels are advisory. World positions use slot-local metres. RGB provides no direct depth measurement. Inspect `geometry_evidence` for position, surface and support evidence.

Reuse an action receipt's `snapshot_id` when it contains the required cameras and calibration. With `has_calibration=false`, calibrated modes including `triangulate`, `push`, `look_at`, `feature_delta`, footprint comparison, `coordinates` and crop overlays are unavailable.

## 1. Localization

Call `locate` with `method` and a top-level `snapshot_id` unless supplying snapshots per triangulation observation.

- **`segment`** accepts `prompt`, integer `point=[row,col]` or `box=[u0,v0,u1,v1]`. A box requires `camera`. Omit `camera` with a prompt for multi-view localization. Combine a prompt with a point or box for `zoom_refine`. Single-view fits remain provisional.
- **Identity checks.** For a known hold, reobserve a visible material point with `expected_uid` set to the existing UID. This checks identity without merging. Inspect `held_identity_check`, including `candidate_found`, `matched_expected_uid` and `held_pose_restored`.
- **Ambiguity.** On a miss inspect relocation diagnostics, `candidates`, `search_region` and `mask_2d`. On rejection inspect `conflicting_uids`, `excluded_cameras` and `recovery_hint`. Compare `candidate_crops` for multiple matches or `identity_state="unresolved"`.
- **`triangulate`** accepts `observations=[{"camera":C,"pixel":[row,col]},...]` from 2–3 distinct calibrated views of the same material point. Subpixels and per-view `snapshot_id` are supported when exposed. Require `geometry.valid`, a ray baseline ≥1° and maximum reprojection error ≤3 px. Mixed snapshots yield conditional geometry with `contact_ready=false`.

## 2. Zero-step planning

Pass one planning request inside `twin_query(kinematics=...)`. Optional `profile`, `position_tolerance_m`, `orientation_tolerance_rad` and `max_steps` belong directly in `kinematics`. Preview using the intended execution options.

`P6` denotes world `[x,y,z,roll,pitch,yaw]` in metres and fixed-axis XYZ radians. Distinguish object poses from TCP poses throughout planning.

### Options and verdicts

- `uid`, `pose`, `poses` and `waypoints` return `kinematics.arms[arm][i]`. Check `evaluated`, `reachable` and `reason`. An unevaluated target has no reachability verdict.
- Inspect `nearest_feasible_alternative`, `escape_candidates`, `sidestep_plan` or `rebranch_hint` when offered. Check any blocked clearance stage before relying on direct endpoint reachability.
- `push`, `look_at` and `transform` return `kinematics.best` and `candidates`. If `best=null`, inspect candidate `reasons`.
- Use the selected `move` or `moves` with the corresponding verified options. For coupled plans, match `stage_move_options` to the intended stage. Re-preview changed targets or options.

### Pickup and placement

Request `{"uid":U}` with optional `approach`. To include placement, add either `place_pose` or `receiver_uid` with `place_mode` (`inside`, `on_top`, `align`). Both `place_mode` and optional `place_z_clearance_m` require `receiver_uid` and exclude `place_pose`.

Input `place_pose` describes the object in world coordinates. When the desired object orientation is upright and its reference frame is upright at zero roll and pitch, use `[x, y, z, 0, 0, yaw]`; otherwise use the required object orientation. Check `place_pose_frame_warning`. A top-down gripper's pitch belongs to its TCP pose.

`kinematics.coupled_plan` is an output. Inspect the proposed TCP stages `pregrasp_pose`, `grasp_pose`, `lift_pose`, `preplace_pose`, `place_pose` and `post_release_pose`. `place_verified=true` establishes reachability only. Verify orientation, seating and support separately. On failure inspect `place_rejection_reason` and `next_step`.

### Transfer

`{"transfer":{"uid":U,"target_pose":P6}}` plans from the desired world object pose. Optional inputs include `arm`, `force_handover` and `keep_clear_axis`. Supply `clearance_m` only with `keep_clear_axis`.

Check `direct_single_arm_feasible` and `best`. Direct plans provide `pick_pose` and `final_pose`. Otherwise assess a permitted supported relay using `relay_guidance`, `stage1_relay_plan` or `suggested_relay_object_pose`, or inspect a feasible two-arm handover.

Handover plans identify both arms and provide `arm1_pick_pose`, `handover_obj_pose`, `arm1_handover_pose`, `arm2_pre_handover_pose`, `arm2_handover_pose` and `arm2_final_pose`. Verify receiving contact before releasing the supporting grasp. Check `advisory_only` and `obstructed_untracked` when present.

### Push and transform

Prefer native `twin_query` modes (`kinematics.push`, `kinematics.transform`, `compare_uid`, `coordinates` and `feature_delta`) over computing offsets or projections in shell scripts.

- **`push`** requires `push_uid` and either `target_uid` or `target_xy_m=[x,y]`. Optional inputs include `stroke_m`, `turn_deg` or `target_yaw_deg`. Inspect `approach_pose`, `stage_pose`, `contact_pose`, `push_pose`, contact height and `torque_per_force_m`.
- **Direct TCP `transform`** takes `xyz_m`, `approach` and `jaw_axis`. Specify the world direction of local `+X` toward the fingertips and signed `+Y` along the closing axis. Reversing the latter swaps pad and camera sides.
- **Held-object `transform`** accepts `held_uid` with `delta_xyz_m` or `delta_rpy_rad`, a world object `place_pose`, or `receiver_uid` with `place_mode`.
- **Feature alignment** requires a current top-level `snapshot_id` and exactly one of `held_uid` or `arm` inside `transform`. Supply `feature_world` and `target_world`. Add both `axis_world` and `target_axis_world` for directed alignment.
- **Pivot** uses the same snapshot and subject requirements with `pivot={"point_world":P,"axis_world":AX,"angle_rad":A}`. Optional `feature_world` is a sibling of `pivot`. Check `turn_rad` and `remaining_rad` and re-query from measured state after each incremental turn.

On `transform_rejection`, inspect `subject`, `reasons`, `next_step`, measured drift and `held_target_check`. Replace a missing held binding with an arm-based transform only after visually verifying a rigid grip and remeasuring the feature. Re-establish an uncertain receiver independently.

### Raw targets and observation

`{"pose":P6}` previews one TCP endpoint. `poses` and `waypoints` accept 1–4 independent endpoints evaluated from the current state. They do not simulate a sequence. For `poses`, inspect `best_feasible_index[arm]` and the corresponding verdict.

`look_at` requires `distance_m` and either `look_at_uid` or `look_at_xyz_m`. Optional `keep_clear_targets=[{"arm":ARM,"pose":P6}]` checks each proposed working pose for simultaneous dual-arm coexistence from the current measured state. Inspect `working_arm_clear` and `stay_parked_recommended`. Capture after parking to verify visibility, then recheck the working path from measured state.

### Direction and transit

Before descending to a tight-clearance or custom-computed contact or staging pose, back-project the TCP pose and reference points onto live RGB with `crops[*].overlay_poses` and `overlay_xyz_m`, or preview `kinematics.pose` with `overlay_direction=true`. Check for sign or offset errors before moving.

Treat `transit_obstacle_warning` (O9) as possible envelope overlap. For `poses`, `affected_pose_indices` uses `index_base=1`, matching `input_index` and `best_feasible_index`. Check the selected route, swept load, endpoints and untracked obstacles. Resolve unexpected overlap before moving. The vertical lift suggestion (`recommended_transit_z_m`) applies only to clear free transit with verified overhead clearance. Never break instructed surface contact.

Use `overlay_direction=true` in `kinematics` to resolve a sign or frame ambiguity. Check the signed returned step separately from the requested turn. Set `overlay_direction=false` on repeated verified previews. `overlay_cameras` selects views.

Inspect `direction_overlay.views[cam]` and the legend `WORLD AXES | VIEW | SIDE DEPTH`. In `REQ: OUT / OPP: IN`, `OUT` points toward `CAM` and `IN` (`INTO` the view) points away. Follow `pixel_coordinate_note` on the original RGB. Only `crops[*].overlay_direction` uses compact markers `⊙` toward the camera and `⊗` away.

## 3. Spatial and visual queries

### Objects and footprints

Inspect `objects` or `inventory` for `uid`, `label`, `family`, `xyz_m`, `size_m`, `quaternion_wxyz`, quality and tracking. Query by `uid`, `label` or `term`. `include_asset=true` requires `uid` and excludes `label` and `term`.

Add `compare_uid` to a `uid` query for alignment. `footprint_plane` accepts `support`, `top`, `center` or `auto` and excludes `plane_z_m`. Use `compare_snapshot_id` with both UIDs for a prior reference. Inspect `polygon_xyz_m`, `obb_extent_xy_m`, `pose_reliable`, `directed_yaw_deg` and `alignment`. Check `rotation_ambiguous` and the 180° alternative. Resolve facing with well-separated directed landmarks.

### Crops and overlays

Pass `snapshot_id` and up to four `crops`, each with `camera` and `box_xyxy`. Optional fields include `size_wh`, `grid_px`, `resample`, `overlay_uids`, `overlay_xyz_m`, `overlay_poses` and `isolate_uids`. Use `press_bottom_<camera>` to inspect a press-bottom frame.

- Wrist crops report `view_orientation_vs_head`. Set `upright_to_head=true` for reading orientation-sensitive details. Omit `grid_px`, `isolate_uids` and `overlay_*` in this mode.
- `stats` accepts `compare_snapshot_id`, `change_threshold`, `min_area_px` and `components` drawn from `dark`, `bright`, `enclosed_holes` and `changed`. Require `stats.diff.comparable=true` before interpreting differences.
- For `overlay_direction` on calibrated unrotated crops, supply `start_world` and `end_world`, or `point_world`, `axis_world` and signed `angle_rad`. An optional `reference_point_world` adds a second trace.

### Coordinates and feature measurements

Pass `snapshot_id` and `coordinates={"cameras":[...],"points":[...]}`. Each point uses one of these forms.

| Input | Meaning |
|---|---|
| `world_xyz_m` | Project a world point into the selected cameras |
| `camera`, `pixel_rc`, `plane_z_m` | Intersect a pixel ray with a specified height |
| `camera`, `pixel_rc`, `uid`, optional `plane` | Use the object's `center`, `top` or `support` plane |
| `camera`, `pixel_xy` | Use table height without `plane_z_m`, `uid` or `plane` |

Require reliable height provenance for object-derived planes. Verify `height_provenance.source_uid` and `reliable` before using the height. Inside `coordinates`, `directed_axes=[{"from_index":i,"to_index":j}]` uses zero-based point indices. Read `heading_deg` or `heading_rad`. Two axes also provide the signed `directed_turn`.

`feature_delta` requires a current `snapshot_id` and `observations` containing `camera`, `fixed_rc` and `moving_rc`. Use 2–3 views or one view with `plane_z_m` or `uid` and explicit `plane`. Check `status`, `uncertainty_mm` and `reason`.

For surface fitting, pass `snapshot_id`, `camera` and `point=[row,col]` or `box=xyxy`. Inspect `surface.found`, `xyz_m` and `normal_world`. Optional `plane_z_m` enables a conditional `plane_estimate`.

## 4. Receipts, quality and identity

Zero lag does not establish fit. Distinguish measured rise from predicted displacement. A lone coarse refit at steady gap warrants an independent view before changing a secure grasp.

- **Action evidence.** Inspect `action_effect.complete`, `holding`, `disturbed_neighbors`, `release_arm`, UID-specific `events` and `events_omitted`. Measured elevation supports lift verification. `inside_xy_of_uid` describes planar overlap only.
- **Attachment.** `held_by` identifies the bound arm. Inspect `attachment` (`confirmed`, `suspect`, `candidate`), `feedback.arm_reconciliation`, `held_check` and `transit_slip_diagnosis`. Occluded held poses remain conditional. Reobserve the object and support after `release_unverified`, `unsupported_midair` or `released_unseen`.
- **Quality and tracking.** `quality` describes geometry confidence (`fit`, `conditional`, `weak`, `coarse`, `inferred`). `tracking` describes observation and identity history, including `tracked`, `occluded`, `uncertain` and `lost`. A cached `stationary_occluded` pose requires renewed evidence before tight contact. For `pose_valid=false`, follow `pose_limitation` and `pose_next_evidence`.

Use `twin_resolve_identity(action="merge", uid=..., target_uid=..., snapshot_id=..., expected_scene_version=..., reason=...)` only for confirmed duplicates. `action="unmerge"` omits `target_uid`.

Use `twin_restore_asset(uid=..., revision=..., expected_asset_revision=..., snapshot_id=..., reason=...)` with the latest fully covered snapshot. Reobserve after unmerge or restoration before relying on the geometry for contact.
