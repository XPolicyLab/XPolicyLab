---
name: robodojo-return-to-start
description: Plan clearance and verify joint or manual return.
---

# RoboDojo return-to-start

Follow the [general workflow](../../../general/SKILL.md) for return timing and completion. Preserve any required final hold or contact. If one arm must stay loaded or stationary, return only the free arm when required.

## 1. Clear and plan the return

Before a full return, verify that placed objects rest stably and both hands are empty. Fully open narrow or closed jaws with `release` without `opening_m`. Confirm opening and settlement.

Withdraw along the free entry axis until the fingers clear any constrained contact. Retract above surrounding obstacles before crossing the scene. Account for contact exit, both return legs, settling and catch-up using observed executed steps and public per-call limits. For sequential moves, recheck the second route from the acknowledged first endpoint.

Call `move(return_to_initial=true)`. Keep any explicit `max_steps` within the tool's public per-call limits. Inspect `total_executed_native_steps`, `feedback.homing_clearance_routing`, `feedback.home_reached`, `stop_reason` and both arms' measured poses. Verify that the return left the scene undisturbed.

## 2. Verify and complete a partial return

For a single-arm return, `initial_joints_not_reached` or residual pose error after `initial_joints_reached`, use the measured step-0 reference.

1. Retrieve `control_pose` from retained `initial_step_zero` state or `view_env_state(step=0)`.
2. Construct the target from its XYZ position and `rpy_xyz_rad`. Never pass `euler_deg` to `move`.
3. Establish a clear route and stage near the reference if necessary. Use `move` with the returning arm's target and `profile="precision"` for final alignment.
4. Compare measured position and orientation with step 0. Recheck the other arm and the scene.

Verify both position and orientation against the initial robot state before `finish`. Matching the grasp-site position alone does not establish that the original arm posture has been restored.
