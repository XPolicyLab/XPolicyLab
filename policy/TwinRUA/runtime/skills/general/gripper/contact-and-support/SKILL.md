---
name: contact-and-support
description: Plan supported sliding, pushing, restraint, articulated motion and gathering, and verify physical effects from pressing and striking.
---

# Supported motion & axial contact

## 1. Supported contact & pushing

### Respect the contact constraints

Distinguish the instruction's restrictions before choosing a manipulation method.

- **No lift** requires continuous support. Preserve the specified method and tool throughout recovery. Never substitute grasp-and-slide for instructed pushing or fingertips for a required tool.
- **Instructed pushing or a grasp ban** requires `grasp(policy="disallow")` at step 0 before physical action. Keep jaws open throughout pushing. Never bypass a closure ban through `move`. Use `kinematics.push` and footprint comparison with calibrated geometry. Otherwise use verified RGB relations and bounded motion only where contact and clearance are clear.

Check the policy before any other action that can close the jaws, including bare-hand pressing in §2.

### Supported sliding when grasping is permitted

Use this method only when grasping and sliding are allowed and no push or tool is prescribed. Select opposing faces with adequate pad overlap and fingertip clearance. Preview the grasp and destination, allowing for the offset between the grasp site and the object's reference point during rotation.

1. Descend with open jaws and verify contact height against the support. Close without lifting. Check measured gap, jaw settlement, pad contact and object support.
2. Maintain the measured engagement height during translation and yaw. Keep the object supported throughout the path. Omit `gripper_opening_m` on loaded moves to retain preload.
3. Monitor actual support, fingertip clearance and object motion. Stop on vertical drift, snagging or slip. Avoid upward corrections while gripping. If support becomes uncertain, preserve the grip until support is restored.
4. Release fully at the supported pose and confirm the jaws are open and settled before withdrawing. Inspect the settled footprint and directed facing from fresh RGB.

### Plan and adjust open-jaw pushes

Prefer native `kinematics.push`, footprint comparison, `coordinates` and `kinematics.transform` for offsets and projections. Use custom shell scripts only when native previews cannot represent the required contact geometry.

Compare source and target footprints with `twin_query(snapshot_id=SID, uid=SRC, compare_uid=TGT, footprint_plane="support")`. Resolve ambiguous facing from directed landmarks when orientation matters.

Preview a bounded stroke with `twin_query(snapshot_id=SID, kinematics={"push": {"push_uid": SRC, "target_uid": TGT, "stroke_m": STROKE}, "profile": "precision"})`. Use `target_xy_m` for a measured destination and `turn_deg` or `target_yaw_deg` for a specified turn. Historical goals require the preserved target position and orientation.

- Inspect `kinematics.best`, contact height and the sign of `torque_per_force_m`. Check the path through `approach_pose`, `stage_pose`, `contact_pose` and `push_pose`.
- Before descending to contact height at a tight-clearance or custom-computed staging pose, back-project the candidate TCP pose (`overlay_poses`) and contact and target points (`overlay_xyz_m`) onto live RGB with `twin_query(crops=...)`, or preview `kinematics.pose` with `overlay_direction=true`. Verify the staged TCP and both open jaws lie in clear space outside the footprint.
- Descend outside the footprint with both fingers clear. Approach the selected face without straddling the object or catching neighboring features.
- Start with a short `precision` stroke. Inspect translation and yaw relative to the support. Use the observed response to choose subsequent strokes.
- Reduce stroke length near the goal or after overshoot. Change the contact point, height or direction if the object spins, tips or fails to slide as intended.
- Disengage before `hold` or repositioning so residual contact cannot continue driving the object. Verify the settled pose before another correction.

### Restrain receivers and follow linkages

Use the free arm to stabilize a sliding or tipping receiver on its rigid body. Keep the opening, moving parts and working-hand exit path clear. Verify that the working object advances relative to the receiver during a short controlled motion.

Maintain restraint through placement, release and working-hand withdrawal. Release the assisting hand once the receiver is stable. Never test-lift against a restraint or pull closed hands apart.

For a hinge or linkage, identify the fixed base, pivot and moving member. Follow the natural constrained arc in bounded segments. Check relative motion at the joint and stop if the base moves or the mechanism binds.

### Sweep and gather

Locate the required tool's working edge, loose material and receiving opening. When permitted, orient a movable receiving opening close ahead of the material. Keep the edge low enough to engage the material without digging into the surface.

Use one continuous bounded pass across the full target travel unless contact evidence changes. Avoid 2–3 cm lift-reset cycles. Between passes, reset in clear air with `standard` or `approach`, lifting only enough to clear obstacles (~4–5 cm when sufficient).

Inspect overhead RGB for scatter, remaining material and collector movement. Re-localize the edge after slip or reorientation.

## 2. Axial contact (press, strike & insert)

### Choose the operation and check policy

Identify the movable surface, inward axis, initial state and observable effect before contact. Use the dedicated `press` tool instead of repeated `move` and `hold` commands.

- Use `press(arm=ARM, mode="press", ...)` for slow, quasi-static axial depression. It cannot substitute for a strike when impact velocity matters.
- Use `press(arm=ARM, mode="strike", ...)` for a crisp impact with a held striking tool. The stroke stops on detected impact and retracts without dwelling.
- Use `press(mode="insert")` only for actual axial mating. Start centered without radial search. Consider a small `search_radius_m` only for a verified shallow lateral miss with withdrawal clearance and stable grip. Stop on deep resistance, axial slip or lack of progress. [Verify relative seating](../manipulation/SKILL.md) in RGB before release.

Check the instruction and existing grasp policy before bare-hand pressing. Bare-hand `mode="press"` automatically closes open empty jaws in clear air at entry. Never use it when jaw closure is forbidden or when it would capture an object contrary to the instruction. Use only a permitted contact method appropriate to the requested effect.

### Align the working end

`entry_pose` and `target_pose` locate the world TCP. For a directed held-tool stroke, supply both alignment axes in `twin_query(snapshot_id=SID, kinematics={"transform": {"held_uid": U, "feature_world": TIP, "target_world": GOAL, "axis_world": TOOL_DIRECTION, "target_axis_world": INWARD}})`. For a visually verified rigid grip without `held_uid`, remeasure the tip and use `"arm": ARM`.

Positive axial lead (`feature_clearance_along_axis_m`) means tip first. Below 10 mm inspect the entire path closely. Vertical clearance alone cannot establish lead on an oblique stroke. For downward strokes with a lateral grip, keep the wrist camera above if possible. Verify fingertips clear the support so finger contact cannot mimic tip contact. Balance overhang against torque and reorient if the fingers or housing would touch first.

For repeated actuation, stage just clear of the fully reset surface. Align entry and target with the stroke axis. Use only the travel and withdrawal needed for an unambiguous cycle. Disengage completely before lateral motion.

### Read contact and recovery evidence

When descent occurs, inspect `press_bottom_head` and `press_bottom_<arm>_wrist` from `press_bottom_snapshot` or `feedback.bottom_observation`. Match images by `image_cameras` and compare with post-retract RGB.

Look for centered contact, axial displacement from rest, rebound and the requested visible effect. Distinguish target motion from movement of the tool, housing or supporting base.

| Evidence | Interpretation and response |
|---|---|
| `deep_stable_resistance` or `strike_contact` | Sustained resistance or impact was detected. Verify the contacting feature and actual effect visually. |
| `stable_contact_stop` | Inspect for genuine depression against a stop or premature contact with the housing. Confirm axial movement before counting a stroke. |
| `travel_complete` | Inspect `surface_crossed`, contact evidence and both image phases. A soft mechanism may move with little resistance. Resolve uncertain contact before repeating. |
| `strike_missed_clear_air` | Count no impact. Recheck the tip, surface position, alignment and available travel. |
| `deflected` or `edge_pinched` | Inspect `feedback.deflection`, gap changes and bottom RGB for off-axis slip or edge contact. Check whether actuation occurred before disengaging and re-centering. |
| `rebounded_after_crossing` | Check the deepest aligned contact, return motion and settled state. Establish whether the stroke already took effect. |
| `pre_close_obstructed`, `entry_not_reached` or `retract_blocked` | Inspect `stop_evidence`, `entry_transit`, measured pose and clearance. Restore a clear path before further motion. |

Check `feedback.retract_completed` before moving laterally. Bare-hand pressing leaves the jaws closed. When switching away from pressing, `release` and verify opening before transit. At `native_end`, inspect the final evidence without issuing further motion.

### Preserve exact counts

Never perform unrequested calibration presses. Every physical contact can count.

Track confirmed physical strokes, uncertain contacts and requested state transitions separately. Verify each stroke from contact and effect evidence before repeating. For toggles, compare the pre-stroke state with the settled post-retract state. Preserve confirmed strokes even if the functional goal remains incomplete.

Resolve ambiguous outcomes before another attempt. Repeat a confirmed miss only after correcting its cause. For additional requested strokes, verify any required reset or rebound first.
