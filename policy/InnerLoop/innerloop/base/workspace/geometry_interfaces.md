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
| `geom.triangulate(p1, d1, p2, d2)` | `(point, miss_distance_m)`: closest-line midpoint and residual; `p1,p2` are origins and `d1,d2` directions. Rejects zero/parallel rays; verify that the point projects in front of both cameras and matches the same feature. A low residual alone does not validate correspondence. |
| `geom.fit_circle_px(xs, ys)` | `(circle, rms_px)`, with NumPy `circle=[u_center,v_center,radius_px]`; needs at least three matching finite boundary pixels. |

### Measuring in the images, and the move that brings two things together

| Function | Return value and meaning |
| --- | --- |
| `look.region(camera, seed_uv, tol=20, box=None, observation_id=None, save=None)` | Dict (the `mask` is left out when printed): `ok`, `centroid_uv`, `bbox_xyxy`, `area_px`, `axis_deg` (long axis in the image, degrees from +u toward +v, 0..180), `length_px`, `width_px`, `touches_border`, `mean_rgb`, `mask` (H x W bool), `camera`, `source_observation_id`; `path` when `save` is given. The thing containing `seed_uv`: like-coloured pixels around it, stopped at image edges, thin bridges to neighbours cut. `tol` is a colour distance (CIELAB, lightness counted less); raise it for a shaded thing, lower it when the region spills. `{'ok': False, 'reason'}` when the seed sits on an edge or on texture. |
| `look.find(camera, reference, near_uv=None, radius=120, scales=(1.0,), min_score=0.6, observation_id=None)` | Dict: `ok`, `center_uv`, `shift_px`, `score`, `runner_up`, `scale`, `was_uv`. Where the patch `reference` (a dict with `camera`, `source_observation_id`, `bbox_xyxy`, as returned by `obs.save_crop` or `look.region`) is now, searched within `radius` px of `near_uv` (default: where it was). Not ok when nothing matches or two places match equally. A patch does not survive a large change of size or direction; pass `scales=(0.8, 1.0, 1.25)` after moving the camera toward or away from it. |
| `geom.hand_shift_to(arm, thing, z=None, distance_m=None)` | Dict: `shift` (NumPy world vector: translate that arm's target by it), `point`, `axis_point`, `along_jaw_mm`, `across_jaw_mm`, `distance_mm`. `thing` is a pixel of that arm's own wrist image or a `look.region` of it; exactly one of `z` (world height of the thing, for a region the height of its middle) and `distance_m` (beyond the grasp point along the tool axis). After the shift the tool axis passes through the thing. `along_jaw_mm` does not depend on the depth given; `across_jaw_mm` changes by a third to a half of the depth error. With a region also: `length_mm`, `width_mm`, `long_axis_to_jaw_deg` (0: fingers would close on its two ends; 90: across its width), `turn_deg` and `turn` (rotation vector about the tool axis that brings the jaw across the width), `long_axis` (world unit vector). |
| `geom.locate(view_a, view_b)` | Dict: `point` (NumPy world point), `miss_mm` (distance between the two rays at their closest approach), `height_above_table_mm`. Each view is `[camera, [u, v]]` or a `look.region` result; two different cameras of one observation. Raises when the point would lie behind a camera. |
| `geom.offset_on_plane(camera, uv_from, uv_to, surface_point, surface_normal=None)` | NumPy world vector from what is seen at `uv_from` to what is seen at `uv_to`, both on the plane through `surface_point` (with `surface_normal`, or facing the camera). |

Centring a hand over a thing before closing (the arm hovers above it, tool axis down):
```python
arm = 'right'
thing = look.region(f'cam_{arm}_wrist', [330, 150])          # a pixel well inside the thing
move = geom.hand_shift_to(arm, thing, z=0.80)                 # 0.80: the height of its middle, as well as known
print(thing, {k: v for k, v in move.items() if k.endswith(('_mm', '_deg'))})
target = geom.translate_points(geom.target_from_state(obs.state()['state'][arm]), move['shift'])
if move['long_axis_to_jaw_deg'] < 45:                          # the jaw runs along it: turn to close across its width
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
| `geom.translate_points(target, displacement)` | New target: all three points translated by the world displacement in metres. |
| `geom.rotate_points(target, pivot, rotation_vector)` | New target dict rotated about a world pivot. Rotation-vector direction is the world rotation axis; its norm is the angle in radians. This is not an Euler-angle triple. |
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
