---
name: evidence-driven-gripper
description: Plan and verify manipulation.
---

# Evidence-driven manipulation

Derive object identities, roles, quantities, order and final relations from the current instruction and live observations. Preserve relevant references, verified outcomes and unresolved uncertainties across context changes.

Prefer `twin_query` for geometry, visual inspection and motion previews. Use the [Twin manual](../robodojo/twin/SKILL.md) for query contracts. Avoid custom image processing, projection, pose-fitting and IK scripts when the available tools answer the question.

## 1. Establish constraints and references

- **Determine the grasp policy at step 0.** For instructed pushing or a grasp ban, call `grasp(policy="disallow")` once before the first physical action, omitting `targets` and `steps` (zero steps). Otherwise include `policy="allow"` with `targets` on the first intended `grasp` call. Keep jaws open for pushing. Never bypass a closure ban through `move`. Preserve method, tool, order and support through recovery. Never substitute grasp-and-slide for instructed pushing, fingertips for a required tool, or a push, sweep, drop or collision for required transport. Verify identities, destinations, neighbors and prerequisites before irreversible actions.
- **Preserve necessary references.** Use `view_env_state(step=0)` to retain initial arm poses and any goal-defining object poses, directed landmarks or order. For changing scenes or turn-taking, consult the [manipulation playbook](gripper/manipulation/SKILL.md).
- **Localize promptly.** Start with `locate(method="segment", snapshot_id=SID, prompt=...)` for the next object and its receiver. Omit `camera` for multi-view localization. Resolve ambiguities using appearance, physical dimensions and additional views. Check occlusion by the arms before concluding that an object is absent.
- **Read markings upright.** Wrist cameras rotate with the arm. Read orientation-sensitive markings and spatial order from the fixed `head` view or use `wrist_view_orientation` or a wrist crop with `upright_to_head=true`. Select measurement pixels on the native unrotated image grid.
- **Reuse action receipts.** `move`, `grasp`, `release`, `press` and `hold` return state, feedback, action evidence and a `snapshot_id`. Inspect the final `head` image and available participating wrists. Reuse the snapshot when it contains the required cameras and calibration. Call `capture_scene` only for missing or outdated evidence.
- **Respect acknowledgements.** An `artifact_error` indicates an image delivery problem. Recover visual evidence without replaying acknowledged motion. Plan withdrawal and required return using observed executed steps and public per-call limits.

## 2. Plan reach, posture and clearance

### Frames and planning

Use `twin_query(kinematics=...)` to preview difficult approaches, coupled pickup and placement, transfers and constrained motion. Check both the proposed endpoints and the intervening route.

- World positions use metres. When the desired object orientation is upright and its reference frame is upright at zero roll and pitch, use `[x, y, z, 0, 0, yaw]`; otherwise use the required object orientation. A top-down TCP can use `pitch = 1.5708`. Keep object orientation separate from gripper orientation.
- For six-value motion poses use `control_pose.rpy_xyz_rad`, never `euler_deg`. Supply fixed-axis XYZ angles in radians within `±2π`.
- Choose the approach and closing axes from accessible contact surfaces, jaw opening, neighboring geometry and the intended subsequent motion. Preorient in clear space. Check wrist joint margin before committing to a loaded turn.
- Prefer a direct route when one arm can reach both pickup and destination safely. Consider a supported relay or verified two-arm handover when necessary. Preserve continuous support throughout any change of grasp.

See the [manipulation playbook](gripper/manipulation/SKILL.md) for difficult grasps, deformable materials, alignment, engagement and handover. See the [contents-transfer playbook](gripper/contents-transfer/SKILL.md) when the contents themselves must move.

### Clear transit and final entry

- **Clear transit.** Keep empty grippers fully open when unobstructed. Use `standard` for clear travel and `approach` for closer staging. Establish a high corridor before lateral travel, accounting for the entire fingers, held object, wrist, forearm and other arm.
- **Bounded entry.** Stage clear of the highest swept obstacle with room for arrival error. Measure alignment and standoff. Restage if too far for a short, straight `precision` entry.
- **Controlled exit.** After release, verify jaw opening and withdraw along the free entry axis until the fingers clear the object or engagement. Retract vertically clear of surrounding obstacles before crossing the scene. Avoid low lateral sweeps.
- **Supported motion.** When continuous support is required, maintain contact with the support throughout the permitted motion. Consult [contact and support](gripper/contact-and-support/SKILL.md) for sliding, pushing, restraint and articulated motion.

### Views and coordination

Check `transit_obstacle_warning` independently of reachability. Resolve unexpected overlap along the selected path, including load overhang and untracked objects. Apply a lift suggestion only to clear free transit. Preserve required surface contact.

Park a clear observing wrist for repeat views and recheck the working route after parking. After disengagement, combine independent clear-air withdrawal and staging in one dual-target `move` only when both swept corridors, loads and visibility remain clear. Otherwise park the free arm to the side. Keep contact, closure, verification and release ordered.

Use current receipt images first. Check sync age. Ask one focused `visual_audit` only for a remaining contradiction that changes a consequential decision. If unavailable or inconclusive, use a genuinely different view. Never repeat the same question on unchanged evidence.

Treat visual-review uncertainty as missing evidence. Never discard a confirmed grasp or redo verified work solely on an audit comment. Require corroboration from raw RGB or measured gap evidence. Preserve observed counts and earlier process evidence.

Read the direction overlay legend `WORLD AXES | VIEW | SIDE DEPTH`. In `REQ: OUT / OPP: IN`, `OUT` points toward `CAM` and `IN` (`INTO` the view) points away. Follow `pixel_coordinate_note` when selecting pixels. Compact depth markers belong to `crops[*].overlay_direction`.

## 3. Grasp and verify

Tool completion establishes what the controller executed. Verify attachment, support, seating and actuation independently from measured state and visual evidence.

### Opening and settlement

Set any necessary pre-grasp `gripper_opening_m` in clear air and verify `opening_reached` (when aperture measurement is available; visually otherwise) before entering a confined space. See the [robot reference](../robodojo/robot-reference.md) for metric opening semantics.

After `grasp`, inspect the measured gap, closure outcome and jaw settlement when available. Never lift with `jaw_velocity_settled=false`. Use one brief follow-up `grasp` only if `closure.outcome="still_closing"` and contact remains aligned. `hold` cannot confirm jaw velocity. When jaw aperture measurement is unavailable (`gripper_opening_m` is `null` or `opening_status="unknown"`), preserve closing preload by omitting opening on loaded moves and verify retention, clearance and release visually in RGB.

A residual gap indicates resistance. Identify what lies between the pads using both the wrist and external view. Thin or compliant material may remain pinched even when closure reports `closed_empty`. Inspect before reopening.

### Retention and placement

- When lifting is permitted, make one short `precision` lift. Once `head` and wrist RGB confirm co-motion off the support, switch immediately to `standard` for clear lift and carry. Do not chain `precision` lifts in free space. For supported contact, verify retention without lifting.
- Omit `gripper_opening_m` during a carry to preserve closing preload. Account for the offset between `control_pose` and the held object's relevant surfaces or features.
- Inspect `action_effect`, `feedback.arm_reconciliation`, `empty_grasp_guidance` and any `held_check`. Stop dependent work on `invalidates_dependent_grasp_or_carry`, grip drift, `grasp_slip_warning`, `slip_detected_arms` or visible displacement within the jaws.
- Before releasing, verify the intended position, orientation and support. Resolve directional ambiguity using visible landmarks. After opening and withdrawal, confirm stable placement and inspect neighboring objects for disturbance.

## 4. Axial contact

Use the dedicated `press` tool when exposed. Choose `mode="press"` for sustained axial contact, `mode="strike"` for an intended impact, or `mode="insert"` only for actual axial mating. Start centered without radial search. Check working-tip geometry and clearance using [contact and support](gripper/contact-and-support/SKILL.md).

Bare-hand `press` can close the jaws even when grasping is disabled. Avoid it when closing is forbidden. It leaves the jaws closed after retraction. Open them before subsequent empty transit or homing.

Verify the physical effect independently of `bottom_confirmed` or `strike_contact`. Match `press_bottom_*` and post-retraction images using `image_cameras`. For stateful or counted actions, resolve uncertain outcomes before repeating. Avoid unrequested test cycles.

## 5. Recovery

Read the [motion recovery guide](../robodojo/gripper/motion-control/SKILL.md) on `planning_rejected`, `target_not_reached`, `tracking_interrupted` or `unsafe_motion`. Reconcile the actual endpoint and affected objects before issuing another motion.

On `phase_stagnation`, preserve support, disengage safely and change the approach, contact geometry or arm. If order permits, pursue an independent unfinished goal while reconsidering the blocked operation. Planning failure alone does not justify completion.

## 6. Return and finish

Preserve any required final hold or contact. Otherwise verify stable support, clear the hands and follow the [return procedure](../robodojo/gripper/return-to-start/SKILL.md) when homing is required. Verify both position and orientation against step 0. Avoid unnecessary intermediate returns.

Call `finish` after checking every requested relation and effect. If `ended=false`, inspect the fresh images, `arm_return_status`, `twin_status`, `finish_review_ledger` and any `visual_critic` verdict. Review `weakest_evidence` and any `since_previous_attempt` changes.

- When `finish` is blocked (`early_finish_blocked=true`), `ended=false` is authoritative even if the visual review accepts. Check process and posture separately. For a disputed relation, compare a fixed-view reference crop if comparable and verify displacement with calibrated evidence. Increase the physical margin on the weakest verified shortfall while protecting completed work. Recheck any required return. Do not repeat `finish` or `hold` on unchanged evidence.
- If unblocked with `confirmation_required=true`, confirm only when all requirements are verified and the review remains valid. Use read-only queries on the `finish` snapshot if needed. Motion or compaction resets confirmation.

Distinguish episode termination from verified task success.
