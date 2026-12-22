---
name: robodojo-perception-reference
description: Slot coordinates, calibration, pixels and wrist views.
---

# RoboDojo perception conventions

## World, optical and pixel coordinates

- World positions use slot-local metres with the parallel-environment origin removed. Optical axes are `+X` right, `+Y` down and `+Z` forward.
- Use zero-based pixel centers `[row,col]` for `locate` (`segment` takes integers, `triangulate` accepts subpixels), `feature_delta` and `coordinates.points[*].pixel_rc`.
- `coordinates.points[*].pixel_rc` requires `plane_z_m` or `uid` with optional `plane`. `coordinates.points[*].pixel_xy` uses `[col,row]` at table height only and excludes `plane_z_m`, `uid` and `plane`.
- `box` and `box_xyxy` use `[x_min,y_min,x_max,y_max]` with columns along X and rows along Y. `intrinsic_K` uses `(col,row)` and already includes pixel-center offsets. Preserve separate `fx` and `fy` without adding half-pixel shifts.

## Calibration and snapshots

`camera_calibration[camera]` provides `intrinsic_K`, `T_world_from_optical`, `image_size` and `image_path` for that snapshot's original grid. Wrist motion changes the extrinsics. Always match calibration to the image being measured.

Reuse calibrated action receipts. Call `capture_scene` with an optional `cameras` subset for missing views or calibration. `view_env_state` accepts either `step` or `record_index` and optional `cameras`.

With `has_calibration=false`, repeated capture cannot enable calibrated 3D geometry. Use RGB relations and bounded motion.

## Upright wrist views

Wrist cameras rotate with the arm. Read orientation-sensitive markings from fixed `head` or inspect `orientation_vs_head` and `control_pose.wrist_view_vs_head`.

`wrist_view_orientation` reports `quadrant`, `head_up_in_wrist_deg` and `upright_rotate_cw_deg` per arm. With `snapshot_id` and `arm`, request `box_xyxy` or `return_upright_image=true`. To preview orientation, supply `arm` and `pose` without image options.

See the [Twin manual](twin/SKILL.md) for `upright_to_head` crops. Select measurement pixels on the native unrotated grid.
