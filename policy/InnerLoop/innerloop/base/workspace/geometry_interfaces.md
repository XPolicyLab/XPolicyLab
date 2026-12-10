# Geometry helper interfaces

Units, common calculations and robot dimensions: `geometry_reference.md`.
World coordinates use metres; pixels use original-image `(u,v)`. Rotation vectors
use radians. Read this file alone to keep the complete contracts in one response.

### Observations and images

| Function | Input and result |
| --- | --- |
| `obs.state(observation_id=None)` | Full observation dict; arms under `['state']['left'/'right']`, matrices under `['calibration']`. |
| `obs.image(camera='cam_head', observation_id=None)` | Independent writable `uint8` RGB NumPy array, shape `(H,W,3)`. |
| `obs.image_path(camera='cam_head', observation_id=None)` | Absolute filename for the original camera JPEG; do not guess filenames. |
| `obs.save_crop(camera, box, path, observation_id=None)` | Save native-resolution PNG/JPEG inside the workspace; return metadata. `box=[x0,y0,x1,y1]`: integer original pixels, exclusive upper bounds. |

`save_crop` rejects invalid boxes/paths and crops over a 1,000-pixel long edge;
it does not clip, resize or pad. Returned metadata: `path`, `source_observation_id`,
`camera`, `bbox_xyxy`, `source_size_wh`, `size_wh`, `original_pixel_offset_xy`,
`scale_xy`, `source_image_sha256`, `sha256`. A copy is saved as `<path>.crop.json`.
Native-crop mapping: `original_uv = crop_uv + original_pixel_offset_xy`, scale `[1,1]`.
Resizing or overwriting the image requires a new mapping.

Pass saved paths in `run_python.return_images` for same-call display (limits in tool
schema). Display errors do not undo Python execution. Use NumPy slicing for manual
crops, or `Image.fromarray(array)` for Pillow operations.

### Camera geometry

Camera functions default to the latest observation. Keyword `observation_id='obs_...'`
selects a historical frame without changing that default; pair it with the same image ID.

| Function | Return value and meaning |
| --- | --- |
| `geom.camera_ray(camera, u, v)` | `(origin, direction)`: two NumPy three-vectors in world coordinates; direction is not normalized. |
| `geom.project_camera(camera, world_point)` | NumPy `[u,v]`; `None` behind the camera. Pixels may fall outside the image. |
| `geom.pixel_scale(camera, world_point)` | Dict: `depth_m`, `horizontal_mm_per_pixel`, `vertical_mm_per_pixel`. Scale at the supplied depth on a frontoparallel plane. |
| `geom.plane_pixel_scale(camera, u, v, surface_point, surface_normal)` | Dict: `point` (world intersection), `du_world_m`, `dv_world_m` (world displacement for one pixel right/down on that plane). Rejects a zero normal, parallel ray or intersection behind the camera. |
| `geom.projection_jacobian(camera, world_point, epsilon_m=0.0001)` | NumPy `(2,3)` Jacobian in pixels/metre, camera held fixed; positive `epsilon_m`. |

Historical-frame example (use an observation ID from the conversation):
```python
old_id = 'obs_00003'  # substitute the intended observation ID
pixels = obs.image('cam_left_wrist', observation_id=old_id)
origin, direction = geom.camera_ray('cam_left_wrist', 320, 240, observation_id=old_id)
print(origin, direction)
```
Reading an old image alone does not switch calibration. The harness configures both
helpers for each new planning observation.

| Other calculation | Return value |
| --- | --- |
| `geom.at_height(origin, direction, z)` | NumPy world point at supplied height `z`; rejects parallel rays and backward intersections. |
| `geom.ray_at_z(camera, uv, z=None)` | NumPy world point where pixel `uv=[u,v]` of `camera` meets height `z` (default `geom.TABLE_Z`). |
| `geom.at_xy(camera, uv, xy)` | Dict: `point` (`[x, y, z]`), `z`, `height_above_table_mm`, `miss_mm`. 3D height on the vertical line through `xy=[x,y]` closest to `camera`'s ray at `uv` (single-view height above a known base). |
| `geom.triangulate(p1, d1, p2, d2)` | `(point, miss_distance_m)`: closest-line midpoint and residual; `p1,p2` are origins and `d1,d2` directions. Rejects zero/parallel rays; verify that the point projects in front of both cameras and matches the same feature. A low residual alone does not validate correspondence. |
| `geom.fit_circle_px(xs, ys)` | `(circle, rms_px)`, with NumPy `circle=[u_center,v_center,radius_px]`; needs at least three matching finite boundary pixels. |

### Measuring in the images, 3D visual hulls, and closed-loop visual correction

| Function | Return value and meaning |
| --- | --- |
| `look.region(camera, seed_uv, tol=20, box=None, observation_id=None, save=None)` | Dict (the `mask` is left out when printed): `ok`, `centroid_uv`, `bbox_xyxy`, `area_px`, `axis_deg` (long axis in the image, degrees from +u toward +v, 0..180), `length_px`, `width_px`, `extremes_uv` (`top`, `bottom`, `left`, `right`, `major_ends`, `minor_ends`), `touches_border`, `mean_rgb`, `mask` (H x W bool), `camera`, `source_observation_id`; `path` when `save` is given. Connected like-coloured region containing `seed_uv`. |
| `look.segment(camera, box, seed_uv=None, iters=5, observation_id=None, save=None)` | Same `Region` dict as `look.region`, segmented inside `box=[x0,y0,x1,y1]` by GMM colour-distribution graph cut (GrabCut) using surrounding pixels outside `box` as background context and optional `seed_uv` as foreground anchor. Use when an object is multi-coloured/patterned or rests on a textured surface where single-colour `look.region` splits or spills. |
| `look.find(camera, reference, near_uv=None, radius=120, scales=(1.0,), min_score=0.6, observation_id=None)` | Dict: `ok`, `center_uv`, `shift_px`, `score`, `runner_up`, `scale`, `was_uv`. Where the patch `reference` (a dict with `camera`, `source_observation_id`, `bbox_xyxy`, as returned by `obs.save_crop`, `look.region` or `look.segment`) is now, searched within `radius` px of `near_uv`. |
| `geom.hand_shift_to(arm, thing, z=None, distance_m=None)` | Dict: `shift` (NumPy world vector: translate that arm's target by it), `point`, `axis_point`, `along_jaw_mm`, `across_jaw_mm`, `distance_mm`. `thing` is a pixel of that arm's own wrist image or a `look.region`/`look.segment` result of it; exactly one of `z` and `distance_m`. With a region also: `length_mm`, `width_mm`, `long_axis_to_jaw_deg`, `turn_deg`, `turn`, `long_axis`. |
| `geom.locate(view_a, view_b)` | Dict: `point` (NumPy world point), `miss_mm`, `height_above_table_mm`, `ray_angle_deg`, `reproj_error_px`. Each view is `[camera, [u, v]]`, `[camera, [u, v], observation_id]`, or a `look.region`/`look.segment` result. Supports two cameras of one observation, or motion stereo from one moved wrist camera across two observations when the target stayed still. |
| `geom.hull_3d(views, grid_mm=4.0, z_min=None, z_max=None)` | Dict: `ok`, `center` (NumPy `[x,y,z]`), `size` (NumPy `[dx,dy,dz]`), `yaw_deg`, `bottom_z`, `top_z`, `height_mm`, `top_point`, `principal_ends`, `voxel_count`. 3D visual hull carved from 2+ `Region` masks (`look.region` or `look.segment` across 2+ cameras or motion-stereo frames), invariant to surface texture or shine; ready for `scene.add(name, h['center'], h['size'], yaw_deg=h['yaw_deg'])`. |
| `geom.offset_on_plane(camera, uv_from, uv_to, surface_point, surface_normal=None)` | NumPy world vector from what is seen at `uv_from` to what is seen at `uv_to`, both on the plane through `surface_point` (with `surface_normal`, or facing the camera). |
| `geom.visual_correction(matches, world_ref, plane_normal=None, gain=1.0, max_step_m=0.06)` | Dict: `shift` (NumPy 3-vector), `shift_mm`, `pixel_error_px`, `predicted_residual_px`. Closed-loop visual servoing step from `(camera, uv_current, uv_goal)` (solved on `plane_normal`, default horizontal `[0,0,1]`) or `[(cam_a, uv_cur_a, uv_goal_a), (cam_b, uv_cur_b, uv_goal_b)]` (full 3D `[dx,dy,dz]` via stacked image Jacobians). |
| `geom.draw(camera, path, points=(), targets=(), lines=(), box=None, rays=(), grid=False, scale=1)` | Dict: `path`, `drawn`, `original_pixel_offset_xy`, `size_wh` (`scale_xy` when `scale > 1`). Projects world marks, epipolar `rays`, and original-pixel `(u,v)` `grid` onto `camera` (with optional `scale=2..8` zoom on `box` crops). |

Example call sequence combining `look.region` and `geom.hand_shift_to` on a wrist image:
```python
arm = 'right'
thing = look.region(f'cam_{arm}_wrist', [330, 150])
move = geom.hand_shift_to(arm, thing, z=0.80)
print(thing, {k: v for k, v in move.items() if k.endswith(('_mm', '_deg'))})
target = geom.translate_points(geom.target_from_state(obs.state()['state'][arm]), move['shift'])
if move['long_axis_to_jaw_deg'] < 45:
    target = geom.rotate_points(target, move['point'], move['turn'])
```

### Pose targets and finger regions

`target` is a single-arm action dict: `target_points` shape `(2,3)`,
`orientation_point` shape `(3,)`, optional `contact_constraint`. It is not an observed
arm or action group. Helpers reject malformed/nonfinite coordinates; schema and
controller validation still apply.

| Function | Return value and behavior |
| --- | --- |
| `geom.target_from_state(arm_state)` | New target from one observed arm. Copies ordered `gripper_pose_points`; puts `orientation_point` 0.1 m behind their midpoint along `tool_axis`. No gripper commands or contact constraint. |
| `geom.pose_target(point, tool_axis=(0,0,-1), jaw_axis=(-1,0,0), arm=None, match_arm_jaw=False)` | New target at `point` with orthogonalized `(tool_axis, jaw_axis)`, preserving exact signed `jaw_axis` by default. Set `match_arm_jaw=True` with `arm='left'` or `'right'` only for 180°-symmetric grasps to pick the smaller turn of `±jaw_axis`. |
| `geom.translate_points(target, displacement)` | New target: all three points translated by the world displacement in metres. |
| `geom.rotate_points(target, pivot, rotation_vector)` | New target dict rotated about a world pivot. Rotation-vector direction is the world rotation axis; its norm is the angle in radians. This is not an Euler-angle triple. |
| `geom.move_feature(arm_or_target, feature_point, to_point, feature_axis=None, to_axis=None, tilt_axis=None, tilt_deg=0.0)` | Rigidly transforms `arm_or_target` ('left', 'right', `arm_state` or `target`) so a world-measured point `feature_point` on the held object or fingers lands at `to_point`, optionally aligning `feature_axis -> to_axis` (shortest arc) and/or rotating by `tilt_deg` about `tilt_axis` through `to_point` with zero drift of `feature_point`. |
| `geom.grasp_reference_for(working_point, tool_axis, jaw_axis, region='front_tip')` | NumPy grasp-reference three-vector placing the selected finger-region midpoint at `working_point`; not a full target. |

Transforms preserve inputs and finger order; other fields, including a fixed-world
contact plane and local working-point offset, remain unchanged.
For `grasp_reference_for`, supported regions are `front_tip`,
`distal_pad_bbox_center` and `grasp_reference`. Axes must be nonzero/nonparallel;
the helper normalizes the tool axis and uses the jaw-axis component perpendicular to it.

## scene: the things a move must keep clear of

The motion layer knows the robot, the table and what is registered here from your own measurements.

| Call | Contract |
|---|---|
| `scene.add(name, center, size, yaw_deg=0, shape='box')` | Registers a thing or replaces the one of that name. `center`: the middle of its volume, world metres. `size`: full extent along its own x, its own y and the vertical; `yaw_deg` turns its x from the world x about the vertical. `shape='cylinder'`: `size` is `[diameter, diameter, height]`. Returns the entry. |
| `scene.remove(name)` | Takes a thing off the list; returns whether it was there. `scene.clear()` empties the list and both hands. |
| `scene.things()` / `scene.held()` | `{name: entry}` of the registered things / `{'left': entry or None, 'right': ...}` of the held things. |
| `scene.hold(arm, size, offset=(0, 0, 0), name=None)` | The thing now in that hand, a box in the hand's frame: `size` along (tool axis, jaw axis, their cross product), `offset` its centre from the grasp point in the same axes. With the `name` of a registered thing, that thing leaves the table list. |
| `scene.release(arm, name=None)` | The hand has let go: the thing is registered where the hand is now, as the upright box that encloses it. `scene.drop(arm)` forgets it instead. |

A group is refused when a moving arm's collision spheres (fingers at their widest for that group) or the points
of the thing it holds come within 3 mm of a registered thing that the group does not list in `touch`; the
refusal and `collision` name the thing, the part and the point. An arm that already stands within that margin
of a thing (it has just released it) may move as long as it does not come closer. Arms that do not move in the
group are not checked.
