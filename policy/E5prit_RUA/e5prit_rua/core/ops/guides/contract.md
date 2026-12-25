# Sandbox Runtime Contract

Snippets run in a per-episode Python sandbox via `run_code` (passing Python source in `script`). All 80 control, perception, geometry, and diagnostic functions come pre-imported globally together with `math`, `np`, `numpy`, `json`, and `SURFACE_Z`. Additional safe imports are restricted to allowlisted math and array helpers (`statistics`, `itertools`, `functools`, `collections`, and pure-array `cv2`).

## Coordinate & Frame Conventions
- **World axes**: Right-handed meters with `+z` directed upward.
- **Target frames**: `ref_frame="grasp"` refers to the pad midpoint; `ref_frame="flange"` or `"ee"` names the wrist mount (`0.145 m` behind grasp along `-tool_x`); `ref_frame="tip"` refers to the distal finger tips (`0.013 m` past grasp along `+tool_x`).
- **Orientation**: Provide degree angles `yaw_deg` (`0` = `+y` away from base, `+90` = `-x` left), `pitch_deg` (`90` = pointing straight down, `0` = level forward), and `roll_deg` (twist around `+tool_x`), or supply a normalized `[w, x, y, z]` `quat_wxyz`.

## Return Payloads & Contact Telemetry
- Single-arm motion receipts report `status` (`tracking_reached`, `contact_stopped`, `blocked`, `path_blocked`, or `dropped`), `lag_mm`, `lag_vector_mm`, `resistance_axis`, `peak_speed_mps`, and `obstacle_warnings`.
- Review `resistance_axis` and `lag_vector_mm` before choosing to withdraw, shift sideways, or re-observe from another angle.

## Zero-Tick Analysis vs Motion Calls
- These analysis, screening, overlay, vision, pacing, memory, and comparison calls spend `0` simulator ticks: `detect_all_3d`, `extract_planar_corners`, `backproject_pixel_3d`, `draw_world_markers`, `test_arm_reachability`, `validate_waypoints`, `dual_arm_gap_check`, `sample_view_poses`, `render_pose_overlay`, `magnify_view_roi`, `intersect_pixels_with_plane`, `intersect_view_rays`, `sense_jaw_gap`, `segment_color_region`, `segment_box_fg`, `match_template_patch`, `reconstruct_visual_hull`, `compute_wrist_align_delta`, `suggest_reachable_poses`, `wam_propose`, `bind_object`, `object_history`, `verify_goal_visual`, `compare_reference_frame`, `get_pace_status`, `query_obstacle_boxes`, `inspect_op_doc`, and `read_ops_guide`.

## Episode Macros & MCP Surface
- Exposed MCP endpoints are exactly: `run_code`, `browse_reference_clip`, `sample_reference_window`, `verify_goal_visual`, `register_macro`, `magnify_view_roi`, `read_ops_guide`, and `complete_episode`.
- Call `register_macro` (fields: `routine_name`, `brief`, `stage_list`, `constraints`, `check_gates`, `source`) to register parameterized helpers for recurring or multi-step routines. Literal 3D position constants are rejected (unit direction vectors remain accepted); macros are callable directly or through `invoke_macro(routine_name, *args, **kwargs)` and are removed at episode end.
