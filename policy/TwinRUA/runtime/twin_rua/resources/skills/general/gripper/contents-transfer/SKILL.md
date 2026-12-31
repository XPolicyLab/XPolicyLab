---
name: contents-transfer
description: Align the pouring lip, regulate flow, arrest spills and recover upright.
---

# Pouring & transferring loose contents

## 1. Acquire and align

Identify the source, receiver and requested quantity for each transfer. Inspect the initial contents of both vessels so receiver gain and source residue can be assessed independently.

For a level side grasp, pass `"approach": [dx, dy, 0]` explicitly in `kinematics`. Grip opposed solid sides within `max_opening_m`, leaving the outlet clear. If the body is too wide, verify a stable alternate feature. Favor wrist roll and preview the swept base, fingers and camera housing through the intended tilt.

Prefer the fuller body near the center of mass. Narrow necks and stems can rotate under gravity during tilt. On `grasp_slip_warning` during lift, stop, restore support and re-grasp before transport.

Verify retention and maintain the upright attitude through lift and carry. If the vessel starts tipped, assess existing flow and recover a stable orientation without losing contents. **Never pre-tilt before reaching the receiver.**

Measure corresponding lip and inner-rim points in two calibrated views. Aim inside the opening. For an angled or narrow outlet, bias the lip upstream by ~0.2–0.4 × the opening radius toward the approach side to allow for horizontal stream travel. Never shift downstream or raise height when the stream nears the far inner wall. As the tilted base clears, progressively lower the drop to ~1–4 cm above the rim before outflow starts, using `z_support + H*cos(theta)` to verify the clearance. Allow for pose uncertainty and keep the entire sweep clear.

## 2. Pivot about the pouring lip

Rotating the TCP in place swings an offset lip away from the opening. Use a right-hand signed turn about the measured lip, with a horizontal world axis perpendicular to the pour direction. Preview a clear pre-flow turn as follows.

```text
twin_query(snapshot_id=SID, kinematics={
  "profile": "approach",
  "transform": {
    "held_uid": U,
    "pivot": {
      "point_world": LIP_XYZ,
      "axis_world": AXIS,
      "angle_rad": ANGLE
    }
  }
})
```

If `held_uid` is unavailable, visually verify a rigid grip and remeasure the lip before replacing `"held_uid": U` with `"arm": ARM`.

Check the signed `turn_rad`. `approach` pivots allow up to 0.50 rad (~30°) for clear pre-flow tilts and immediate spill-arrest tilt-backs, while `precision` pivots remain at 0.25 rad near active flow. A long lever can shorten either turn to preserve chord clearance. Verify reach for the holding arm and execute the returned `tcp_pose` with the verified options. Read the quaternion through Euler jumps. TCP tilt can be 90° with the vessel upright. Measure object tilt from its base-to-outlet axis (local `+Z` only if aligned). Treat `remaining_rad` as a prediction and recompute from the measured orientation and lip.

If tilt direction is ambiguous, inspect `WORLD AXES | VIEW | SIDE DEPTH` and the requested direction, such as `REQ: OUT / OPP: IN`. `OUT` points toward `CAM` and `IN` (`INTO` the view) points away. Check `pixel_coordinate_note` and `crops[*].overlay_direction`. Reverse the signed angle and preview again if the requested turn leads away from the receiver. Set `overlay_direction=false` on repeated verified previews.

## 3. Regulate tilt by observed flow

- **Before flow**, use the largest verified bounded turn consistent with clearance, grip and distance to flow onset. Use `approach` for clear turns. Avoid a chain of tiny `precision` turns while material is well below the lip.
- **Near onset or the requested amount**, reduce to small, bounded `precision` increments. During active flow keep the outlet over the receiver and regulate tilt by stream direction, rate and material still in flight.
- **If the stream overshoots or spills outside the receiver, arrest flow immediately** with a decisive, safe tilt-back about the current lip. If clear, shift the lip toward the approach side while reducing tilt. Never `hold` or unwind in tiny increments while spilling. Verify alignment and drop height before resuming.

After each turn, inspect fresh post-motion RGB from the receipt for actual rotation, grip and clearance. While transferring, compare the stream and source loss with receiver gain and scatter. Use `capture_scene` only for unresolved evidence that changes the next action. If a secure, non-spilling load turned the wrong way, reverse toward upright and recheck the sign. If a spill occurred, verify unoccluded drainage before stopping and check or drain remaining source contents when receiver fill may be insufficient.

## 4. Complete delivery and recover upright

For a **partial transfer**, judge delivery against the requested quantity, accounting for material still in flight. Reduce tilt over the receiver to stop flow before withdrawal.

For a **full transfer**, if flow stalls early, verify actual vessel-axis tilt in RGB independently of commanded wrist angle. With residue, secure grip and clear sweep, continue toward inversion (~150–165°) over the receiver before unwinding. Confirm emptying and receiver gain independently.

Recover upright over the receiver while residual contents could still flow. Once verified empty, withdraw clear and unwind directly in moderate, previewed `approach` wrist turns of ~45–60° (0.8–1.0 rad), rather than chaining tiny increments. Check grip and clearance without repeating flow checks.

For set-down, use the measured base offset and support height. Verify support, release when required and exit along the free axis. Check final posture and delivered quantity. After a spill, reassess what recovery is feasible and permitted.
