---
name: manipulation
description: Choose stable grasps, verify placement and mechanical engagement, transfer loads between arms, and track scene identities and motion.
---

# Grasping, placement & transfer

When the goal depends on an initial layout or observed sequence, preserve the references in §4 before disturbing or obscuring the scene.

## 1. Grasp geometry, retention & deformables

### Choose contacts from solid local geometry

A mask center can fall in a hole, rim gap or taper. Inspect opposing surfaces, pad overlap and clearance for both fingers throughout approach and closure.

Use `twin_query(kinematics={"uid": U})` to screen grasp candidates. Add `receiver_uid` and `place_mode` or a destination `place_pose` for a `coupled_plan`. Check `grasp_stability_warning` and inspect `recommended_grasp_pose` when available. If the projected width exceeds `max_opening_m`, find a narrower stable section or change the approach.

- For **tall or hollow bodies**, prefer a side grasp when clearance and contents permit. Keep filled open vessels upright per [contents transfer](../contents-transfer/SKILL.md).
- For a rim pinch, descend to `grasp_site.z < z_rim` so both pads engage solid vertical wall, one inside and one outside. After thin-gap slip or `grip_gap_drift_warnings`, restore support and deepen engagement before retrying.
- Before a tilted or oblique re-pick, verify coupled post-grasp reorientation and destination IK.
- For **slender or tapered parts**, grasp a fuller cross-section near the center of mass. Close across the narrower span with pads parallel to opposing faces.
- For **low or flat parts**, descend cleanly until the pads overlap the sides while the fingertips remain clear of the support.
- For **handled or irregular parts**, choose a straight stem, handle or opposing flats. Leave the working end, mating surfaces and required exit path unobstructed.

### Verify retention and recover

Check the measured opening before entry when available. After `grasp`, inspect the closure outcome, measured gap, jaw settlement (when measured; never lift with `jaw_velocity_settled=false`) and contact in wrist and head RGB. When jaw aperture measurement is unavailable (`gripper_opening_m` is `null`), rely on wrist and head RGB to confirm retention, clearance and release. Omit `gripper_opening_m` on loaded moves to preserve preload.

For an unconstrained pick, verify that the object follows the pads during a short `precision` lift before carrying. When continuous support is required, use [supported contact](../contact-and-support/SKILL.md) instead.

| Observation | Response |
|---|---|
| `closed_empty` or `empty_grasp_guidance` despite reaching the pose | Inspect for material below the pads, a cavity or displacement. If empty, reopen and revise depth, center or approach. Check thin material visually first. |
| `wedged_zero_travel` or blocked closure | Identify the obstructing rim, neighbor or support. Disengage along the entry path and realign before closing again. |
| Object shifts or tilts, `grip_gap_drift_warnings`, `grasp_slip_warning` or `slip_detected_arms` | Stop transport. Restore support gently when permitted and re-grasp across more stable faces. A steady gap alone cannot exclude slip. |
| Loss during carry | Inspect the last observed transport corridor, using `transit_slip_diagnosis` when available. Reacquire from the actual resting pose. |

### Handle deformable material

Track the relevant corners, edges, layers and folds. Re-localize them after each lift, drag or release. Thin cloth or flexible sheets can remain pinched even when closure reports `closed_empty` or `thin_gap_retained`. Inspect wrist and head RGB and use a short permitted lift to verify attachment before reopening.

Use the lowest carry height that avoids trailing drag and excess tension while retaining reach. Lay down edges and corners without bunching. Unless continued contact is required, open fully, verify release and withdraw along a clear surface normal. Allow brief settling only while the contour changes. Inspect the settled outline, layers and folds in fresh RGB.

## 2. Placement, orientation & engagement

### Distinguish object and tool poses

Input `kinematics.place_pose`, `kinematics.transform.place_pose` and `kinematics.transfer.target_pose` describe world object poses. The planning output `kinematics.coupled_plan.place_pose` and command inputs `move.targets[*].pose`, `press.entry_pose` and `press.target_pose` describe world TCP poses at `x5_grasp_site`.

Preserve the offset between the grasp site and the relevant object feature using `kinematics.transform` with `held_uid`, `feature_world` and `target_world` or a measured `pivot`. A `coupled_plan` with `place_verified=true` screens reach. Verify actual clearance, seating and orientation visually.

### Resolve directed facing

1. Compare asymmetric footprints with `twin_query(snapshot_id=SID, uid=U, compare_uid=REF, footprint_plane="support")`. Add `compare_snapshot_id` for a historical reference.
2. Check `alignment.heading_180_resolved`. When facing remains ambiguous, identify corresponding tail-to-head landmarks in RGB and supply them through `coordinates.directed_axes`. Use the valid signed `directed_turn.delta_yaw_rad` about world +Z.
3. Read markings relative to the fixed `head` view or request a crop with `upright_to_head=true`. Use native image coordinates for pixel measurements.
4. After a drop or bounce, check whether the object flipped face-down. Yaw rotation cannot restore an inverted face.

### Place into receivers and onto fixtures

Stage just outside engagement. Compare orthogonal crops or a measured `feature_delta` for lateral offset, depth and yaw at the actual opening and seating surface. Check both swept ends. If the receiver moves, stabilize it when permitted and refresh its pose.

Use `wrist_align` only for unresolved lateral error at the working feature on a suitable horizontal plane visible to the wrist. Require a stable target identified by `uid`, `point_xyz` or a label with measured `z_m`. Preserve standoff. Check the full proposed translation, orientation, tip offset and clearance. If localization or residual error does not improve, change evidence source instead of looping.

- For containment, establish stable support before release unless the instruction permits a drop. Withdraw clear of the rim and verify settled containment without bridging, tipping or following the fingers out.
- For elevated or lateral fixtures, establish position and height from independent views. After release, back out straight along the physical open or entry axis in `precision` before lifting. Check the entire withdrawal path for interference.

Verify each item's settled height, orientation and support before proceeding to the next item.

### Insert, turn and fasten

Keep pads clear of the entering end. Verify polarity and facing of asymmetric features from an unobstructed view. Align position, angle and insertion axis for a short straight `precision` entry.

Use `press(mode="insert")` only for actual axial mating. Start centered without radial search. Enable a small `search_radius_m` only on evidence of a shallow lateral miss with verified withdrawal clearance and stable grip. Stop on deep resistance, axial slip or lack of progress. A narrowing gap without relative advance in wrist RGB can indicate slip. Never twist or force a wedged part. Withdraw axially clear of the full engagement length before lateral motion.

For threaded or rotary engagement, grip the minimum span across opposing flats away from corners. Maintain axial alignment and limit each engaged turn by flat contact and wrist margin. Check rotation, gap growth and cam-out after each turn. Re-index only on stable support by releasing, unwinding clear and re-grasping.

Before release, verify relative axial advance and level seating against the fixed base in independent RGB views. TCP travel alone cannot establish engagement.

Perform free reorientation in clear space. Preview the swept volume of the load, fingers and housing. Split large loaded pitch or roll turns into bounded steps and verify retention between them. If wrist limits block the turn, use a permitted stable placement and re-grasp with a more favorable orientation.

## 3. Relay & two-arm handover

Check direct single-arm reach first through `coupled_plan` or `twin_query(kinematics={"transfer": {"uid": U, "target_pose": P}})`. Prefer a feasible direct transfer unless the instruction requires a handover.

### Relay on support

When neither arm spans the transfer, prefer a central tabletop relay if intermediate placement is permitted and the method allows it. Verify that both arms can reach the relay, the object can rest stably, and the receiving arm will have a graspable section after release.

Use `stage1_relay_plan` or `suggested_relay_object_pose` when suitable. Place, release fully, withdraw clear and re-localize the object from the new snapshot before planning the receiving grasp.

### Transfer in mid-air

Use airborne transfer only when lifting is permitted. When continuous surface support is required, maintain that contact throughout transfer and any change of grasp.

When a relay is unsuitable, verify the `kinematics.transfer` handover plan for both arms. Reserve the working end with `keep_clear_axis`. Check mutual reach, finger clearance, forearm corridors and the exposed grasp section.

1. **Present the object.** Verify donor retention in head and wrist RGB. Move the closed donor to the planned presentation pose and stage the open receiver.
2. **Align the receiver.** Confirm the receiving opening and measured standoff in receiving wrist and head RGB. Check that both pads will surround exposed solid material clear of the donor fingers. Make a short straight entry and close while the donor remains still.
3. **Verify receiver grip.** Check enclosure, measured gap, settlement and visible contact. Exclude obstruction by the donor. Keep both hands stationary while they constrain the same object.
4. **Transfer support.** Keep the receiver closed and still. If measurable, ease donor pressure with a partial `release` strictly between the current gap and full opening. Verify the change and receiver retention without slip before fully opening the donor.
5. **Withdraw and verify.** Confirm the donor is open, exit straight along its entry axis before lifting, and inspect independent receiver retention before carry.

Never release the sole airborne support or pull two closed hands apart. If mid-air handover is blocked or fails, keep donor support, reopen the receiver and withdraw clear. After one failed preview or closure (including a blocked `grasp_closure`), switch to a stable tabletop relay when allowed, within the receiving arm's reach. After a drop, locate the actual resting pose.

## 4. Scene memory, turn-taking & moving targets

### Preserve identity and order

Before disturbance, record goal-defining step-0 `uid`s, positions, directed landmarks, orientations and sequence order. Keep these historical references separate from live pose estimates across compaction. Preserve unresolved placements and engagements.

Update live locations from observed motion. Treat stale snapshots and occluded predictions as historical evidence until refreshed. Recheck identity and visibility before precise contact.

### Observe live turns

Track the observed sequence separately from the other participant's withdrawal. Wait using bounded `hold` intervals until fresh observations across successive `state.native_steps` establish that the turn is complete and the working area is clear. Respect any additional waiting conditions. Read-only queries advance no physics.

When the instruction requires returning to the initial waiting posture between turns, follow the [return procedure](../../../robodojo/gripper/return-to-start/SKILL.md), preserving any required hold or stationary arm. Confirm the other participant has completed the action and withdrawn before resuming.

### Intercept moving targets

Timestamp fresh world positions in executed steps (`native_steps`). Estimate velocity as `Δpos / Δsteps` and project to now. Refresh if speed or direction changes. At staging, compute the intercept for the end of closure.

`lead position = current position + velocity × (planned descent steps + estimated closure steps)`

Stage the open gripper above the intercept. Keep any wait shorter than the remaining capture window. Once aligned, avoid unnecessary motion, holds or waits for tracking updates. Descend and close decisively, then verify capture before dependent motion. For a moving receiver, update its projected opening at delivery.
