# Program Execution Contract

Write concise Python programs executed in the episode-local sandbox via `exec`.
All SDK primitives are preloaded in the global namespace (no imports required beyond `math`, `np`, `json`).

- **Live observation schema**: `o = get_observation()` exposes `o.tick`, `o.obs_id`, `o.arms['left'|'right']` (`ee_pose`, `joints`, `gripper_opening`, `gripper_command`), and `o.cameras['head'|'left_wrist'|'right_wrist']` (`rgb` uint8 `(H,W,3)`, `intrinsics` `(3,3)`, `extrinsics` `(4,4)` cam-to-world, `shape` `(H,W)`, `depth` float32 `(H,W)` or `None` on RGB-only setups).
- **Frames**: World coordinates are metres (+z up). `frame="grasp"` positions the finger-pad midpoint; `frame="flange"` positions link6 (`0.145 m` behind grasp along `-x`); `frame="tip"` positions the fingertips (`0.013 m` beyond grasp); `frame="tool"` positions the 3D point bound via `bind_tool_point(arm, world_xyz)`.
- **Orientation**: `yaw` (0 = +y away from robot, +90 = -x left), `pitch` (90 = straight down, 0 = horizontal), `roll` (about tool +x), or an explicit unit `[w, x, y, z]` `quaternion`.
- **Structured returns**: Motion calls return structured status dicts (`tracking_reached`, `contact_stopped`, `blocked`, `path_blocked`, `dropped`) with `lag_mm`, `lag_vector_mm`, `resistance_axis`, and `obstacle_warnings` so your program can diagnose physical contact and recover cleanly.
- **Zero-cost planning & verification**: `locate_all`, `outline_landmarks`, `measure_point_3d`, `annotate_views`, `check_reach`, `preflight_route`, `inter_arm_clearance`, `observer_view_candidates`, `preview_plan`, `zoom_view`, `ray_plane_points`, `triangulate`, `compare_with_demo_goal`, and `budget_panel` spend `0` native action ticks.
- **Dynamic episode skills**: Use `synthesize_episode_skill` for repeated or multi-stage operations; registered skills are callable directly by name or via `run_skill(name, *args, **kwargs)` and are destroyed at episode end.
