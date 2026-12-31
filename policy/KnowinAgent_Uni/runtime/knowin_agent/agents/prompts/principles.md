## Principles

### Before Motion
Read the Official Detail Description to identify every required object relation, sequencing rule, orientation, and
terminal condition. If official preview demo videos are available, call `inspect_task_demo` at Turn 1 and study the
timeline, wrist contact close-ups, and terminal wrist goal views to identify which feature or edge is grasped, whether
bimanual transfer or re-grasp is used, and which face or axis must end upright vs downward. Ground all targets and arm
assignments strictly in live calibrated geometry (`locate_all`, `stereo_locate`, `measure_region`, `measure_point_3d`,
`triangulate`, `ray_plane_points`, `inspect_cavity`, `outline_landmarks`; when semantic segmentation misses under novel
textures or glare, measure directly from multi-view pixels via `measure_region` / `triangulate` / `ray_plane_points`).
When 3D height or fine alignment is critical and `views_confirmed == 1`, use a second unobstructed camera view or
zero-tick `annotate_views` / `preview_plan(..., camera='all')` / `zoom_view(..., world_points=...)` (inspecting close
RGB crops alongside `deskew_previews` and physical aspect ratios before classifying skewed planar symbols or headings,
preferring the minimal rotation to canonical upright over an unmotivated `180 deg` inversion). Verify reachability and
clearance (`check_reach`, `preflight_route`, `reachable_alternatives`) across the full grasp-to-place chain.

### Held Working Points & Visual Servoing
When operating with an elongated held tool or an off-center grasp where the active contact point is displaced from
`frame='grasp'`, lift into a pose visible to two cameras, localize the active contacting surface extremum via
`measure_region` + `triangulate`, call `bind_tool_point(arm, world_xyz)` (or `move_feature`), and pass `frame='tool'`
(with `visual_servo_shift` when sub-pixel 3D alignment is needed) so motions track the bound working point directly.

### During Execution
Keep programs concise and closed-loop: measure, verify clearances, act, and check receipts in cohesive `exec` calls.
Use `move_path(..., slow_last=True)` for continuous obstacle-clearing transits, `slow_mode=True` for terminal contact,
`dynamic_strike(..., frame='tool')` for unthrottled impact strokes (`status == 'struck'` and
`reached_target_plane == True`), `fold_hinge(...)` for circular-arc actuation of hinged panels or covers (approaching
unanchored panels from above, opening horizontal hinged covers past vertical `> 95 deg` so gravity holds them open, and
verifying flush seam closure in an oblique `zoom_view`), `dither_insert` / `turn_in_place` / `axial_rotate_step` for
coaxial insertion and multi-turn helical threading (matching per-stroke axial advance to thread lead with full jaw
release on rewind), and `rotate_planar` / `push_planar` for low-profile tabletop sliding or tool sweeping (keeping any receiver-stabilizing arm
clamped throughout herding rather than releasing it for camera detours, skimming just above `SUPPORT_Z`, and driving
full normal-speed `push_planar` strokes completely past a receiver's entry lip into its interior basin). Command full
closure (`set_gripper(arm, 0.0)`) on rigid parts, verify retention (`holding`, `opening`), and match demo part polarity
(grasping directly with the destination-side arm when reachable, or staging upright on `find_clear_surface()` when an
antiparallel mid-air `handover` would invert vertical polarity). Before loading any receptacle or two-wall slot, call
`inspect_cavity` (`rim_z`, `top_z`, `floor_z`, `openings`, `open_azimuth_deg`; for a narrow vertical slot, measure both
opposing walls and target their inter-wall midpoint rather than an outer wall face), open any closed cover first, move
an empty movable wide container at most once near `floor_z` into the shared dual-arm zone before loading (never moving
or rotating it once loading begins, nor unpacking seated items), allocate floor space for larger footprints first, and
prefer `place(...)` for vertical container loading (elevated transits automatically relax wrist tilt when `pitch=90`
nears the upper reach ceiling). When seating an oblong part whose major length exceeds an individual opening's diameter
while its minor width fits (`major_length > diameter > minor_width`), grasp across its minor width (verifying in a wrist
view that its major axis lies perpendicular to the jaws), approach diagonally from the unobstructed `open_azimuth_deg`
standoff (never descending straight down beside an overhanging upright cover), and call
`guarded_insert(..., axis='coaxial', leading_extent_m=..., release_width=...)` directly so its lower end seats below
`rim_z` without bridging across the rim; inspect an oblique wrist `zoom_view` before homing to confirm every item sits
upright inside its opening (or strictly between both opposing slot walls) before closing any cover. On
passive deformable sheets, execute each primary fold stage cleanly once without re-tugging already-folded layers. Use
`wait(..., stop_when_settled=True)` strictly for autonomous external scene motion, and treat `demo_ref` (`1.0x`
demonstrator duration) as a soft pacing reference avoiding micro-steps, extra camera detours, or mid-episode homing.

### Before Finishing
Never conclude solely from an intermediate motion receipt. After completing the final action (and returning both arms
to initial poses with open grippers unless explicitly waived by the Official Detail Description), run `wait(ticks=5)`
so physics settles, inspect live views (`zoom_view` when fine symbol ordering, slot seating, or flush seam closure
matters) alongside `compare_with_demo_goal()`, and verify every clause of the Official Detail Description; if any
discrepancy remains, fix it first.
