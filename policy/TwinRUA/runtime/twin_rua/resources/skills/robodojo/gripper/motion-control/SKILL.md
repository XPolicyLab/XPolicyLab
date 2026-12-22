---
name: robodojo-motion-control
description: Profiles, guards and recovery.
---

# RoboDojo motion control and IK recovery

Preview difficult, tilted or cross-workspace moves with `twin_query(kinematics=...)` at zero physics-step cost. Use the [Twin manual](../../twin/SKILL.md) for input forms and verdicts. Recheck plans after changes to arm position, grip or scene geometry.

## 1. Native controller contracts

### Profiles and tolerances

| `profile` | Default `position_tolerance_m` | Use |
|---|---|---|
| `standard` | `0.03 m` | Clear transit, unconstrained lifts and retractions after clearance |
| `approach` | `0.02 m` | Staging and orientation changes in clear space |
| `precision` | `0.005 m` | Bounded final contact or entry |

Use `standard` and `approach` for fast free-space transit. For short straight entries, `precision` preserves bounded nominal increments (≤12 mm/step). Long loaded moves can cruise faster. Use the returned standoff and planned duration, then restage if needed. Tight endpoint tolerance alone cannot bound every step. Verify the actual endpoint before dependent motion.

Normally omit `steps` on `grasp` and `release`. The defaults of 12 and 8 allow early stopping when enabled. Use one brief follow-up `grasp` only for aligned, still-closing jaws. Verify pad contact separately. A partial opening does not confirm full release.

- **Profile changes.** Use `precision` only for final contact or entry (at most 4–6 cm). Switch immediately to `standard` for clear lifts and retracts. If closed jaws are confirmed empty, reopen them and verify the gap before long transits.
- **Loaded travel.** Carrying an object or retaining a partial opening can impose lower motion limits. Preserve closing preload by omitting `gripper_opening_m`. Check grip stability and load clearance throughout turns and translations.
- **Goal-region recovery.** When exact waypoint IK fails, `move` may select a nearby execution endpoint within the requested tolerances. Inspect `plan.targets[arm].goal_region_recovery` or `goal_recovery` and `execution_target_position` when present. Arrival is evaluated against the original request.

### Clearance and release

`safe_path` checks robot self-clearance, table limits and swept inter-arm clearance. Scene objects and held loads require independent clearance checks. Inspect `transit_obstacle_warning` and verify the complete swept volume.

An optional post-release lift guard may insert a vertical clearance step before low lateral travel after `release`. Straight withdrawal along the entry axis is exempt. Inspect any `post_release_vertical_lift` or `post_release_lift_blocked` evidence and account for executed clearance motion before replanning.

## 2. Stop-reason recovery

Read the failed stage, per-arm rejection and any retreat hint in `feedback.stop_reason`, `stop_evidence`, `plan` and `plan.targets[arm]`. Reconcile acknowledged motion with measured state and RGB. A rejected leg can follow executed clearance motion. A stall alone cannot prove contact.

| Stop reason or cause | Recovery |
|---|---|
| `planning_rejected` with `no_execution=true` | Identify the rejected leg and its cause. Change the plan before resubmitting from the same state. |
| `inter_arm_collision` | Inspect `escape_candidates` and `sidestep_plan` under `plan` or the arm target. Use a suggested sidestep only for an empty, unconstrained idle arm. Verify its actual endpoint and preview the working path again. |
| `ik_failed`, `collision`, `out_of_workspace` | Inspect `nearest_feasible_alternative` and any escape candidates. Revise the approach, height, orientation, waypoint or arm while preserving the required contact geometry. |
| `joint_jump`, `joint_limit`, `ik_branch` | Inspect `rebranch_hint` when available. Preview an intermediate pose, another wrist branch or the other arm. |
| Path exceeds call capacity | Read top-level `capacity_recovery`. Split the route or adjust `max_steps` within the tool's public per-call limits. |
| `target_not_reached` or stepwise `max_steps` | Check measured error, `plan.endpoint_tracking`, `contact_stall_note` and RGB. Retry the same absolute target only after clear progress with an unobstructed route. On a stall or blockage, disengage safely and revise. |
| `pose_reached` with `opening_reached=false` | Inspect `opening_status`, measured gap and finger clearance. Resolve any obstruction before proceeding. |
| `tracking_interrupted` or `reachable_prefix` | Inspect `acknowledged_native_steps`, `plan.tracking_reason`, resting pose, grip and neighbors. Replan from the measured endpoint. |
| `unsafe_motion` or `operator_recovery_required` | Stop dependent actions. Inspect `stop_evidence`, `recovery`, state and fresh RGB. Follow the reported recovery requirements and relocalize disturbed objects. |
| `initial_joints_reached` / `initial_joints_not_reached` | Check `feedback.home_reached` and both step-0 poses. Follow the [return procedure](../return-to-start/SKILL.md) for residual error. |
| `native_end` | Execution has terminated. Inspect `state.ended` and final evidence. |

## 3. Wrist branches and stagnation

Choose the [camera side](../../robot-reference.md) and verify yaw at clearance. A half-turn in yaw preserves a vertical approach ray but can reverse other approaches. Negating a quaternion leaves its physical orientation unchanged.

Check the joint-six seam and minimum joint margin through a loaded turn. Prefer a direct clear axial turn when feasible. Split large loaded pitch or roll changes into previewed moderate turns (~45°), checking both swept ends and retention each time. If blocked, support the load and re-grasp from another accessible face when permitted.

On `phase_stagnation`, preserve support, verify and follow the safe retreat hint, then change the approach, contact geometry or arm. If order permits, switch to another independent unfinished operation. A rejected plan never establishes task completion.
