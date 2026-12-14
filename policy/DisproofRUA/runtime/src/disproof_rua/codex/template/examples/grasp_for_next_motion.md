# Choose a grasp for the next motion

An option when the first contact patch or wrist direction makes pickup unreliable.

Choose a visible contact whose geometry supports both the grip and the next
motion. Seek another view if the first observation shows too little of the body
to assess that contact.

For an observed contact patch, one way to express a chosen direction is:

```python
result = robot.grasp(
    contact, effector=effector,
    approach=approach_direction, closing_axis=jaw_direction,
    clearance=approach_clearance, depth=insertion_depth,
    stop_on_stall=yield_for_inspection,
    position_tolerance_m=contact_position_tolerance,
    rotation_tolerance_rad=contact_angular_tolerance,
)
print(result)
print(camera.observe(save_path="snapshots/grip_check"))
```

Use segment_region or measure_region when available to measure the patch. For
a free object with a clear top-down lift, another option is:

```python
print(robot.pick(contact, edge=observed_edge, effector=effector,
                 stop_on_stall=yield_for_inspection))
```

Another option is to ask for concrete poses before choosing a grip:

```python
surface = None
if camera.frame.depth is None:
    mask = camera.segment_mask(body_box, seed=foreground_seed)["mask"]
    surface = camera.reconstruct_region(body_box, mask=mask, seed=foreground_seed)
options = robot.propose_grasps(camera.frame, body_box, contact_bbox=contact_box, geometry=surface,
                               seed=foreground_seed, effector=effector,
                               save_path="artifacts/grasp_01.json")
for entry in options["candidates"]:
    print(entry["candidate_id"], entry["source"], entry["target"], entry["screen"]["warnings"])
```

After choosing a saved candidate ID, a later script can continue with the same
typed poses and opening, without another generation:

```python
from disproof_rua.robot.artifacts import load_grasp_candidate
chosen = load_grasp_candidate("artifacts/grasp_01.json", selected_id)
print(chosen["history"])
print(robot.grasp_proposal(chosen, effector=effector))
```

Saving is optional; a new batch uses a new filename. See the saved-operation
example for Objects, Regions and motion inputs too. Reassess saved data if the
robot or scene changed. A saved candidate ID belongs to its file; model_index
describes one inference result and is not a persistent candidate identity.

This call tries both geometric rules and GraspGenX. Each entry names its source,
poses and observed-geometry checks. Model confidence and geometric span-margin
scores have different meanings and are not comparable success probabilities.
An apparently high score can still describe a poor grasp for the next operation.
The limit is per source; max_candidates=None exposes all screened distinct
poses. Only almost identical poses merge; other differences remain options.
These checks cover visible gripper geometry, not full-arm reachability.
Geometric options also include visible-surface entry directions and alternative
wrists when the observed patch supports them. An explicit opening=.5, for
example, requests calibrated half-open entry geometry and execution; the default
is fully open. Narrow entry is an option to inspect, not evidence of a good grip.

On hardware exposing check_motion, one additional option is:

```python
candidate = options["candidates"][chosen_index]
print(robot.check_motion(candidate["target"], via=[candidate["pregrasp"]],
                         frames=[camera.frame] if camera.frame.depth is not None else None, contact=contact_patch,
                         opening=candidate["opening"], candidate=candidate))
```

This computes IK and observed collisions without moving. A not_found result is
a search warning, not proof that a pose is impossible. The checked joint branch
can differ from the native controller's motion. A different wrist direction or
station may help; candidate scores alone do not capture this constraint.

After a failed approach, avoid=[candidate] can lower its priority in the same
setup. Changing station, route or observation can make reassessment useful.
The candidate list is advisory; direct grasping and other strategies remain available.
Optional contact tolerances also pass through grasp() and pick() to the final
descent, matching grasp_proposal(). Approach and lifting keep device defaults.
Select the tolerances from the visible contact geometry rather than tightening
every phase indiscriminately.

Before choosing a candidate, consider the held body's later orientation and
working point. After lifting or handover, use observations to check whether the
selected body followed and whether its pose relative to the TCP changed.
If no sensor reports holding, an acknowledged close is not a confirmed grip.
Use a short checked move and images to see whether the object follows before
passing `observed_hold=True` to a subsequent lift or placement.
