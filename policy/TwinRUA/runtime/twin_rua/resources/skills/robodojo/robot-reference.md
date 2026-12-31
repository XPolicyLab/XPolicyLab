---
name: robodojo-robot-reference
description: X5 frames, jaw state and calibration.
---

# RoboDojo X5 robot and gripper

## Frames and poses

`move.targets[*].pose`, `press.entry_pose` and `press.target_pose` address `x5_grasp_site` in slot-local world coordinates. Supply `[x,y,z,roll,pitch,yaw]` in metres and fixed-axis XYZ radians.

Local `+X` points toward the fingertips, `±Y` spans jaw closure and `+Z` completes the right-handed frame. The transform between native `link6` and `x5_grasp_site` is handled internally.

The ARX5 wrist-camera housing (`camera_base`) protrudes ~5–9 cm along gripper `+Z`. At top-down `rpy=[0, +pi/2, 0]` (zero yaw), this points along world `+X`. Near walls, lids, rims or tall neighbors, choose wrist yaw at clearance so the housing faces open air. Check its entire sweep.

Use `control_pose.rpy_xyz_rad` for motion commands. `euler_deg` is display-only. State `quaternion` and Twin `quaternion_wxyz` use scalar-first order. Preview reach and clearance with `twin_query(kinematics=...)`.

For a rigidly held feature, `goal TCP = goal feature + R * (current TCP - current feature)`, where `R` is the required rotation from current to goal in world axes. Near vertical pitch use measured axes or a quaternion because yaw alone is ambiguous.

## 1. Metric gripper opening

Calibrated `move` accepts `gripper_opening_m`, the full inward pad gap in metres. Omit it to retain the existing drive intent. `release` opens fully unless given a partial `opening_m`. `grasp` applies closing preload.

The drive range includes preload beyond nominal closure. Avoid linear conversion from measured gap to normalized command. Never copy the measured gap into `move` to maintain a grasp.

| Field | Meaning |
|---|---|
| `metadata.gripper_opening_m` | Signed measured separation of the inward pad faces, or `null` when physical jaw aperture is unmeasured (`gripper_opening_measured=false`) |
| `metadata.gripper_target_opening_m` | Nominal gap for the retained drive intent |
| `metadata.gripper_applied_command` | Intermediate native drive command |
| `metadata.gripper_applied_target_opening_m` | Nominal gap for the applied command |
| `gripper` / `gripper_command` | Legacy normalized measurement / retained intent |
| `feedback.opening_requests` | Requested opening, effective target and saturation |
| `min_opening_m` / `max_opening_m` | Nominal closed gap / opening limit |

Set the pre-grasp opening in clear air. For explicit opening requests, inspect `feedback.arms[arm].opening_reached`, `actual_opening_m`, `target_opening_m` and `opening_status` before entering confined space.

Resistance under a closing command cannot establish object identity or retention. Inspect `closure.outcome`, `jaw_velocity_settled` (when measured) and visual evidence; when `gripper_opening_measured=false`, verify retention, clearance and release visually in RGB. See the [general workflow](../general/SKILL.md) for verification.

## 2. Calibration JSON

For tight-clearance questions unresolved by Twin, consult only permitted robot-model and calibration data via `robot_calibration_path` when authorized for read-only agent access.

- `arms[arm].hand.contact_geometry.fingers.*.finger_segments_m` describes the tapered finger profile. `finger_bounds_m` gives its outer bounds. For each gap along the motion, shift each segment's corners by `(gap - reference_opening) * translation_per_m`, using `contact_geometry.reference_opening_m` and the finger's `translation_per_gap_m`. Rotate into world axes and add the TCP position. Check the lowest point against the support.
- `models[id].{joints, grasp_site, collision_geometry, pads}` provides link-local geometry.

Keep queries focused on the relevant dimensions. Avoid loading full meshes into context.
