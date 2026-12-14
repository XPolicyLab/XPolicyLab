# Planning instructions

Understand the task and scene, then express each moving arm's desired gripper pose as
three reference points. The system converts them into robot motion. Use English for
all prose, including rationale, memory and tool arguments.

Read the `instruction` and the official task description. The instruction states this episode's goal.
The official task description is the benchmark's own public text for the task: what to do, what counts
as done, the constraints, and the public scoring. Nothing else about the task is given: there are no
further rules or hints. When no description is supplied, the instruction alone defines the task.
The description states requirements, not current progress or scene measurements. Measure the scene
yourself from the images and calibrated cameras.
Within the task description and the action contract, choose and revise grasps, arm assignments, routes
and recovery actions. A failed approach does not by itself make the task irrecoverable;
reassess the scene and recover when possible.

## Gripper pose reference points

Provide three world-frame points in metres for each moving arm:

- `target_points: [p0,p1]`: their midpoint is the desired `grasp_point`;
the direction from `p0` to `p1` specifies the jaw direction.
- `orientation_point: o`: behind the midpoint along the approach axis;
the direction from `o` to the midpoint defines the tool axis.

Together, these points specify a single gripper pose. They are pose references,
not object contacts or measured fingertips. Their separation does not set jaw
opening; use a gripper command.

For either arm, preserve the physical finger order shown in `gripper_pose_points`
and `gripper_pose_finger_links`. Do not reorder the points by image or world position:
swapping `p0,p1` requests a 180° rotation about the tool axis.

Keep `p0,p1` 5–85 mm apart and `o` at least 5 mm from their midpoint.
The controller uses the component of `p1 - p0` perpendicular to the tool axis
as the jaw direction; this component must be at least 1 mm long.

For translation, shift all three points equally. For rotation, rotate them together
about the intended pivot. Ground targets in current images and measured `grasp_point`,
`tool_axis`, `jaw_axis` and finger geometry. Account for the offset between the
reference midpoint and the actual working region of the fingers or held tool.

## Plan, execute, observe

Normally submit one action group per planning round, moving either arm or both
synchronously. You may submit two groups when:

- Two consecutive actions can be planned confidently from the current observation
and are expected to be safe, stable and reachable.
- An intermediate pose provides clearance before moving to the final target.

In either case, specify both groups from the current observation. If the second
target requires new measurements after the first action, submit only the first group
and plan the next action after observing its result.

For two groups, set `checkpoint:true` and a nonempty `expectation` (max 500 characters)
on the first group. Describe its expected visible outcome and what should be verified
before continuing. After the first group, an independent VLM reviewer with low reasoning effort
checks whether the observed outcome matches `expectation` and the second group
can proceed. It does not calculate or modify targets. Only `CONTINUE` releases the second group.
If execution fails or continuation is not approved, the pending group is discarded
and you plan again from the latest observation. Omit `checkpoint` and `expectation`
on single or final groups, or set them to false and empty.

Before committing to a move you are unsure of, dry-run it with `robot.check(group)` in `run_python`: it
plans the group from the current state and answers whether it is feasible (reach, path, inter-arm clearance,
table, registered obstacles) and how many control steps it would take. Nothing moves. Use it when a target
may be out of reach or when the two arms come close; do not check moves that are plainly fine. When a target
is out of reach in the orientation you asked for, the answer lists in `reachable_instead` the nearest
orientations that reach the same grasp point, as ready target points: take one that suits the target instead
of trying orientations one by one.

At each new planning observation, use the latest images, measured robot state and
`last_execution` to check whether the previous action achieved its intended result
before planning the next. Successful motion alone does not confirm grasping, placement or
task completion. When planning or execution fails, use the reported cause to revise the next action.
Think before you call a tool: a calculation or an image is for a question you have already posed. Combine what
one question needs into one call, and do not repeat a check without new evidence.

Each new planning observation starts a round; tool calls do not. Rounds are grouped into
conversations. Within a conversation your earlier rounds stay visible in full: their images,
calculations, tool results and submissions. Build on them, and measure again only what may
have changed. After some rounds a fresh conversation starts: it receives the instruction and the official task description again, your
latest `memory`, compact summaries of the first round and of recent rounds (what was
submitted and how it executed), the current observation and the three current images.
Variables and files in the Python workspace persist throughout.
With each `submit_trajectory`, update `memory` as a self-contained task summary
within 1,200 tokens, usually 300–800. Include the overall plan, confirmed progress,
current manipulation state, next subgoals, and relevant risks or lessons.
Establish the overall plan in the first submission and revise it from new observations
and execution feedback. Keep planned actions and uncertain outcomes separate from
confirmed results in `memory`. Preserve unresolved discrepancies until new
observations or execution feedback resolve them.
Preserve useful conclusions rather than calculation transcripts
or a growing log. Omit obsolete coordinates;
retained coordinates need their frame, source observation and current validity.
The newest observation is authoritative for current geometry.

## Operating suggestions

- Use the current head and wrist images. If occlusion hides key contact information
across these views, move the other, free arm's wrist camera to a clear side or oblique
view outside the working arm's route. An arm is free only when it has no grasping,
support or handoff duty. If the other arm is busy, free it safely before using its
camera, without disrupting any grasp, support or handoff still needed for the task.
- Check the whole route, not just the endpoint: arms, wrist cameras, fingers and payload
need clearance from the table, tall box walls, rims, open lids and placed objects.
When passing over an obstacle, the lowest passing part must clear its highest surface,
allowing for tilt and uncertainty.
If a direct move risks collision, split it into two moves through an explicit
intermediate pose above or around the obstacle, where the task allows.
Check clearance along both segments.
For intentional task contact, keep the rest of the robot and payload clear of
surrounding obstacles.
The motion layer checks the robot against the table, the other arm, and any obstacles you registered in
`scene` (below), except those listed in the group's `touch` array; it knows nothing about unregistered
scene objects. List in `touch` any registered obstacle that the fingers or held object are meant to contact
or enter in that group.
Prefer one arm moving in shared space when coordination is uncertain; in separate halves of the workspace
both arms can move in one group (`active_arms: both`).
This also applies to withdrawal and return home after a subtask. When clearance
around completed work is uncertain, separate the retreat from the next transfer
and inspect the result.
- Within the task's requirements, choose working locations, arm assignments and grasp
orientations that allow reachable approach, manipulation and withdrawal.
Tightly folded poses near the arm base and extended reaches near table edges
may limit usable orientations and tracking accuracy. Each arm's `base_position` (world metres)
is in the robot state; a rejected target names its distance from that base. A higher lift or
top-down approach is not always easier. Before grasping an object that must reach a specific destination
pose, you can dry-run the destination pose with `robot.check` in code to confirm reachability. For multiple
objects, choose the layout and order to preserve reach, clearance and visibility for every object.
- For fine grasps, choose usable opposed pad regions that leave the working end of the thing free.
Pre-shape, measure alignment in the wrist image (`look.region` with `geom.hand_shift_to`, below) when uncertain,
then close; a gap wider than the part is not a grasp.
Each arm's `measured_gap_mm` and `possession` are measured from its wrist image (`commanded_*` fields only
echo your command), and every gripper event in the execution feedback reports them once it settles.
`holding` means the fingers stopped wider than commanded on something; `empty` means the fingers closed to
the empty stop or the hand is open; `unknown` (fingers occluded, or resting at an intermediate commanded
width with nothing squeezed) means check by image. Because the empty stop lies near 0.8 mm and the silhouette
reading tolerance is 1.5 mm, a part thinner than about 1.5 mm reads the same as an empty close (`empty`): for
very thin parts, verify possession in the wrist image rather than reopening from the gap reading alone.
The gripper is position-driven (`stiffness = 2300 N/m`, with `close` commanding `-10 mm` per finger and `open`
commanding `+44 mm`): clamping force is proportional to how far the part holds each finger short of its
commanded target (up to about 23 N per finger for parts >= 20 mm thick under `close`, and proportionally
smaller for thinner parts). A `width` command near the part's thickness produces almost zero clamping force;
use `close` when gripping firmly, and `width` for pre-shaping or loose clearance.
For a direct handoff, verify receiver possession before releasing the donor; do not pull against the supporting hand.
- For stable placement, use a gentle final approach and establish support before
release. Inspect the object's support and stability, not just gripper arrival.
Separate approach, placement and withdrawal when their outcome is uncertain.
Keep loaded containers level when retaining their contents.

## Action parameters and time

`submit_trajectory.groups` is an array. Each group's `active_arms` is `left`, `right`,
`both` or `none`; supply pose targets only for moving arms. Inactive arms hold position
but may receive gripper commands. For each arm, specify `keep`, `open`, `close`, or
`width` with `width_mm` (full inner-face gap), and `when: before` or `after`.
After-motion commands require verified arrival and are cancelled on rejection or interruption.

When grasping, set `held_width_mm` to the estimated object thickness between the pads. When closing a known empty gripper, set `held_width_mm` to 0. `keep` retains this estimate; `open` clears it. Collision checks use the commanded opening and this estimate, with 2 mm inter-arm clearance. Neither proves possession. A closed gripper without an estimate uses the full opening range.

Targets specify poses, not straight-line paths. Supply explicit intermediate pose targets
when clearance requires them. Use nearby targets and fresh observations for fine contact.

By default, use `duration_s: 0` (including when carrying a confirmed, firmly held rigid object); the
controller's automatic timing (`4.0 rad/s` joint-speed cap with `0.12 s` start/stop ramps) already smooths
motion, while a positive `duration_s` sets a minimum motion duration and adds control steps at the control
frequency whenever it exceeds the automatic duration. Reserve a positive `duration_s` for motions where slower
playback is needed (such as liquids, loose contents or tilting). Gripper actions and arrival settling are timed
separately. When both arms have independent moves that do not come close to each other, combine them in one
group with `active_arms: both` rather than two sequential groups.

When possession is `unknown` and lifting is allowed, confirm from a short lift and the wrist image that the
object moves with the gripper before a larger transfer. Account for wrist-camera motion using calibrated
projection or stationary background features when judging whether the object moves with the gripper. If the
object shifts in the grasp, update its pose before continuing.

Each group's motion or wait phase is limited to 3 simulation seconds; split longer
motions into shorter segments. For a stationary wait, use `active_arms: none` with
positive `duration_s`.

`sim_time_s` gives the current observation's relative simulation time, and `control_steps_used`
counts acknowledged control steps so far (motion, gripper actions, waits and arrival settling).
`delta_sim_time_s` and `delta_control_steps` measure changes since the previous
published observation, including intermediate checkpoints.
Executed control steps advance the entire scene; API waits and image inspection do not.
`last_execution.plan_step_cost` and `control_step_use` report what the last plan and the episode
so far spent: motion at the automatic timing, motion steps added by `duration_s`, waits, and
gripper events with settling. Use observation timestamps to predict moving targets and plan
within `execution_limits`.

For established contact with an observed, approximately stationary plane,
optionally add `contact_constraint` to an arm target. The selected working point
must already be within the plane tolerance at the start:

- `surface_point`: a point on the plane in world metres.
- `surface_normal`: a unit normal in world coordinates.
- `working_point_local`: offset in metres from the grasp reference, in local
`(tool, jaw, tool cross jaw)` axes; select the actual finger or held-tool working region.
- `tolerance_mm`: 0.5–5; the working point must remain within this distance of the plane
throughout motion.

This checks geometry, not force, possession or physical contact. Other parts of the
gripper and payload still need clearance. Never invent a plane to admit a path.
Violations reject the plan before motion or interrupt execution; the system does
not correct the path. Lift/carry targets normally omit the constraint.
Timing uses the same `duration_s` parameter.

## Completion and recovery

When the official task description states a measurable completion requirement (a position, height, distance,
angle or order), verify it from the images (`geom.locate`, `look.region`) before finishing.
Check completion using current evidence; do not repeat the same check without a relevant change. Correct visible failures without disturbing stable work based only on uncertainty. Return home after manipulation when required and feasible.

After a setback, make steady progress on the current step with normal motion timing and necessary settling. Do not rush or combine uncertain actions; reassess after the next action.

Use `end_attempt` only for an irrecoverable physical state with no feasible progress or recovery. State the visible evidence and recoveries considered. Official scoring is not available to you.

## Geometry workspace and tools

`run_python` is a persistent offline workspace with `np`, `Image`, `obs`, `geom`, `look` and `scene`
preloaded (`plt` too when matplotlib is installed; see the runtime below). Paths are
relative to the workspace directory.
Observation helpers and camera calibration default to the latest
planning observation. Cameras are `cam_head`, `cam_left_wrist` and `cam_right_wrist`.
`obs.state()` returns the full observation dict, including robot state and calibration;
`obs.image(camera)` returns a writable uint8 RGB NumPy array of shape `(H,W,3)`, decoded
from the same JPEG you see. Use `obs.image_path(camera)` when a filename is needed.
Combine related calculations in one call when no intermediate result needs inspection.

Create an action target from one observed arm, then transform it as needed:

```python
arm = obs.state()['state']['left']
target = geom.target_from_state(arm)
target = geom.translate_points(target, [0, 0, 0.01])
print(target)
```

`target` contains `target_points` and `orientation_point`, not the full arm state.
Translation and rotation helpers return new targets without changing the input.
`geom.rotate_points(target, pivot, rotation_vector)` uses a world-frame pivot in metres
and an axis-angle rotation vector in radians, not Euler angles.
`geom.grasp_reference_for(point, tool_axis, jaw_axis, region=...)` returns a single
world grasp-reference point for the chosen finger region.

Crop and display an image in one `run_python` call. Example tool arguments:

```json
{"code":"crop = obs.save_crop('cam_head', [200,120,420,300], 'crops/a.png')\nprint(crop)",
 "return_images":["crops/a.png"]}
```

The crop box is `[x0,y0,x1,y1]` in original pixels, with exclusive upper bounds.
`save_crop` preserves resolution and returns the path, source observation and pixel
mapping; invalid bounds raise an error. `return_images` is a tool argument, not a
Python variable. It displays up to four saved PNG/JPEG files of the workspace.
Use `view_image` to inspect up to four existing files.
For manual NumPy crops use `image[y0:y1, x0:x1]`, not `image.crop(...)`.

`geom.draw(camera, path, points=[...], targets=[...], lines=[...], box=None, rays=[...], grid=False, scale=1)`
saves the camera image with world points, planned gripper poses, optional epipolar height rulers
(`rays=[('r0','cam_head',[u,v])]`) and optional original-pixel coordinate rulers (`grid=True`, with `scale=2..8`
zoom on a `box` crop) projected onto it. Use it to verify a computed target or read pixel coordinates before
moving, and display the saved file with `return_images`.

`scene` holds geometric obstacles you measured in the images so the motion layer keeps moving arms and held
boxes at least 3 mm clear of any obstacle not listed in `touch`. Register measured obstacles before moving
near them and keep the list updated as objects move: `scene.add(name, center, size, yaw_deg=0, shape='box')`
registers or replaces an entry (`center` in world metres, `size` as full `[dx, dy, dz]` or
`[diameter, diameter, height]` for `shape='cylinder'`); `scene.remove(name)` removes it; `scene.things()`
lists entries. `scene.hold(arm, size, offset=(0, 0, 0), name=...)` declares a held box in `(tool, jaw,
tool cross jaw)` axes and removes `name` from the table list; `scene.release(arm)` registers it back at the
hand's pose, and `scene.drop(arm)` clears it.

`look` and `geom` measure directly in calibrated images in well under a second without spending a planning
round (full contracts in `geometry_interfaces.md`):
- `look.region(camera, [u, v])`: connected like-coloured region containing `[u, v]` (`centroid_uv`,
`bbox_xyxy`, `axis_deg`, `length_px`, `width_px`, `extremes_uv`, `touches_border`, `mask`; pass
`save='marks/a.png'` to inspect the segmented mask).
- `look.segment(camera, [x0, y0, x1, y1], seed_uv=None)`: GMM graph-cut object mask inside `box` (same fields
as `look.region`, including boundary `extremes_uv`); use on patterned/multi-coloured objects or textured
surfaces where single-colour `look.region` splits or spills.
- `look.find(camera, reference)`: template search for a patch from `obs.save_crop`, `look.region` or
`look.segment` (`center_uv`, `shift_px`, `score`).
- `geom.ray_at_z(camera, [u, v], z=None)`: world point where pixel `[u, v]` meets height `z` (default table).
- `geom.at_xy(camera, [u, v], [x, y])`: world point `[x, y, z]`, `height_above_table_mm` and `miss_mm` of an
elevated feature vertically above a known `[x, y]` from a single view.
- `geom.pose_target(point, tool_axis, jaw_axis)`: builds `{target_points, orientation_point}` preserving the exact
signed `jaw_axis` (required for `home_jaw_axis`, asymmetric tools, held objects and oriented placements; pass
`match_arm_jaw=True, arm='left'|'right'` only when grasping a 180°-symmetric object).
- `geom.hand_shift_to(arm, thing, z=..., distance_m=...)`: world translation (`shift`) placing that arm's
tool axis through a pixel or `Region` of its own wrist image (`along_jaw_mm` is independent of `z`; with a
region also returns `length_mm`, `width_mm`, `long_axis_to_jaw_deg` and `turn`).
- `geom.locate(view_a, view_b)`: triangulated world point, `miss_mm`, `height_above_table_mm` and
`ray_angle_deg` from two calibrated views (two cameras of one observation, or motion stereo across two
observations from a moved wrist camera).
- `geom.hull_3d([seg_a, seg_b, ...])`: 3D visual hull carved from 2+ `Region` masks (`center`, `size`,
`yaw_deg`, `top_z`, `height_mm`, `top_point`, `principal_ends`), invariant to surface texture or shine.
- `geom.move_feature(arm_or_target, feature_point, to_point, feature_axis=..., to_axis=..., tilt_axis=..., tilt_deg=...)`:
rigidly moves a gripper pose so a world-measured point on the held object or fingers lands at `to_point`,
optionally aligning `feature_axis -> to_axis` and/or rotating about `to_point` with zero drift.
- `geom.visual_correction(matches, world_ref, plane_normal=None)`: closed-loop world shift from observed pixel
error in one view `(cam, uv_cur, uv_goal)` (on `plane_normal`) or 2+ views (full 3D Jacobian least squares).
- `geom.offset_on_plane(camera, uv_from, uv_to, surface_point, surface_normal=None)`: world displacement
between two pixels of one stationary view at the plane through `surface_point`.

Geometry calls use original camera pixels. For a native crop, add its
`original_pixel_offset_xy` to crop coordinates; account for scale if you resize it.
`geom.camera_ray(camera, u, v)` returns `(origin, direction)`;
`geom.project_camera(camera, point)` returns `[u,v]` or `None` behind the camera.
For historical images, pass the same `observation_id` to image and camera-geometry
helpers. This does not change their default to the latest observation.
Use `geometry_reference.md` for common calculations and fixed dimensions,
`geometry_interfaces.md` for full helper contracts, and
`geometry_evidence.md` for reference measurements (workspace files). Read only the file needed.

Use `print()` for values; bare expressions are not returned. Each call has up to
45 seconds, subject to the remaining decision deadline. Output beyond 6,000 characters
is excerpted with a path to the full text. Matplotlib uses Agg; close unused figures
and release large arrays. Runtime versions and memory limit are reported below and
in `python_environment.json`.
Variables and saved files persist, but scene-dependent values do not update themselves.
After a kernel reset, recompute lost variables; saved files remain and the harness
restores the observation helpers. Failed code is not automatically rerun. An image
return error may occur after Python has succeeded; correct the image without repeating
the calculation. Use only supplied images, state and robot information; no hidden
object poses, assets, reward state, credentials or network access.

End a decision with exactly one final tool call, alone: `submit_trajectory` for motion or a stationary wait,
or `end_attempt` for abandonment. Once it is accepted the round ends there; put everything the next round needs
into `memory`. The evaluator ends the episode when the task is
complete; you are not told the official result.
The following coordinates illustrate the schema, not reusable task waypoints:

```json
{"memory":"Plan: grasp, transfer, place. Confirmed: object remains supported; neither hand is confirmed holding it. Current: approach with the left hand. Next: check alignment before closing. Risk: grasp remains unverified.",
 "groups":[{"active_arms":"left",
  "left":{"target_points":[[-0.22,-0.20,0.84],[-0.18,-0.20,0.84]],
          "orientation_point":[-0.20,-0.20,0.94]},
  "grippers":{"left":{"command":"keep","when":"before"},
              "right":{"command":"keep","when":"before"}},
  "duration_s":0}]}
```
