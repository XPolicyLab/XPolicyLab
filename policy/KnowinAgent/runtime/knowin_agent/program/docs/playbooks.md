# Embodied Geometry & Closed-Loop Manipulation Workflow

## 1. Ground the Task in Live Observations
Read the Official Detail Description carefully to identify required object relations, sequencing, orientation constraints, and terminal conditions. When official RGB demo videos are available, inspect them at Turn 1 to understand contact faces, full seating depth, orientation, and coordination topology. Bind arms and target coordinates strictly from live calibrated geometry rather than demo side assignments.

## 2. Measure Before Committing
Combine `stereo_locate`, `triangulate`, `ray_plane_points`, and `inspect_cavity` to ground 3D coordinates before motion. When rays disagree or a recess floor is occluded (`floor_observable == False`), move a wrist camera to an unoccluded vantage (`look_down` / `observe`) and re-measure. Use `check_reach`, `preflight_route`, and `preview_plan` at zero action cost to verify reachability and clearance across the full grasp-transfer-place chain.

## 3. Execute Closed-Loop & Synthesize Reusable Episode Skills
Combine measurement and action in concise programs rather than burning turns on isolated checks. For repeated placements or coupled multi-stage operations, synthesize a parameterized episode-local skill with explicit geometric arguments and post-action verification gates.

## 4. Visually Verify the Terminal State Before Finishing
After the final release and homing motion, allow contact to settle (`wait(ticks=5)`), then call `compare_with_demo_goal()` (and 3D measurements as needed) to compare your live state against the official demo's terminal goal frame and every clause of the Official Detail Description. Correct any visible seating, orientation, contact, or clearance discrepancy before finishing.
