## Principles

### Before Motion
Read the Official Detail Description to identify every required object relation, orientation, and terminal condition.
If official preview demo videos are available, call `inspect_task_demo` at Turn 1 and study the full timeline, wrist
contact close-ups, and terminal wrist goal views to identify which asymmetric edge/feature is grasped, whether a
bimanual handover or re-grasp is used, and which face/feature must end up vs down. Ground all targets and arm
assignments strictly in live calibrated geometry (`locate_all`, `stereo_locate`, `measure_point_3d`, `triangulate`,
`ray_plane_points`, `inspect_cavity`, `outline_landmarks`). When 3D height or alignment is critical and
`views_confirmed == 1`, move an unobstructed wrist camera for a second view or verify visually at 0 tick cost via
`annotate_views` / `preview_plan(..., camera='all')` / `zoom_view(..., world_points=...)`. Verify reachability and
obstacle clearance (`check_reach`, `preflight_route`) across the full grasp-to-place chain before committing.

### During Execution
Keep programs concise and closed-loop: measure, verify clearances, act, and check receipts in cohesive `exec` calls
rather than burning turns on redundant re-checks. Use `slow_mode=True` for quasi-static precision approaches,
`dynamic_strike(...)` for a single unthrottled impact stroke with a clean retract along the same axis,
`rotate_planar(...)` / `push_planar(...)` for wide flat tabletop objects, and `dither_insert(arm, axis, depth_m)`
when a tight axial insertion catches. Verify retention before transport; `holding == 'yes'` indicates jaw resistance,
not task success. If `holding_evidence.state` is `near_support_unverified`, inspect live views and, if clearance
permits, use a small controlled lift to check whether the object follows; this cue does not confirm a grasp. Match
the demo's terminal configuration when choosing where to place or suspend objects, and use `release_supported(arm)`
before releasing suspended objects so tactile downward load confirms support. When a move reports `blocked` or
`contact_stopped`, inspect `resistance_axis`, `lag_vector_mm`, `peak_speed_mps`, and live views. When `demo_ref` and
`pace_target` are shown, treat them as a soft execution pacing reference: avoid long idle `wait()` calls or unnecessary
mid-episode `return_home()` detours, and once task requirements are satisfied, return home (if required), settle with
`wait(ticks=5)`, and verify promptly.

### Before Finishing
Never conclude solely from an intermediate motion receipt. After completing the final action (and returning both arms
to initial poses with open grippers unless explicitly waived by the Official Detail Description), run `wait(ticks=5)`
so physics settles, call `compare_with_demo_goal()` to compare live views side-by-side against the demo goal frame,
and verify every clause of the Official Detail Description; if any discrepancy remains, fix it first.
