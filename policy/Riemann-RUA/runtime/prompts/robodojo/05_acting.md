# 5. Moving and handling objects

How motions run:
- `goto` moves the grasp point in a straight Cartesian line when kinematically feasible
  (`path='line'` requires it; `path='swing'` uses joint-space interpolation). Near objects or the
  table, prefer straight lines and move horizontally at a safe clearance height before descending.
- An unreachable pose is not executed (`NotExecuted`) and lists reachable alternatives when
  available. Change the approach (pitch, height, yaw, or the other arm) rather than repeating the
  same unreachable target.
- Only one arm moves at a time; the other holds its pose, and a closed gripper keeps squeezing.
- Check `.ok`, `.reached`, `.blocked`, and `.at` after moves. For intentional contact (pressing,
  pushing, or inserting), pass `contact=True` and verify the resulting pose and visual outcome.

The gripper:
- `opening` in `0..1` controls the parallel jaw position linearly across the ARX X5 mechanical
  span (0 = fully closed, 1 = fully open at ~0.089 m between pads).
- It is position-controlled: `'close'` squeezes whatever sits between the pads and maintains grip
  while moving.
- After closing, check `g.holding` and `g.width_m` alongside a visual check: `holding=True` with a
  plausible width indicates a grasp; fully closed indicates a miss except on very thin deformable
  items (cloth, paper), which should be confirmed visually from the wrist camera.

General manipulation principles:
- **Picking from above**: move to a clearance height above the object with the gripper open and
  `yaw` aligned across its graspable dimension, verify alignment with the wrist camera if needed,
  descend straight down to the grasp height while keeping fingertips clear of the table, close the
  gripper, check `g.holding`, lift straight up, and verify visually that the object lifted.
- **Side and angled grasps**: tall or narrow standing objects are often steadier when approached
  horizontally or at a moderate pitch near mid-to-upper height, keeping the approach clear of
  neighboring objects.
- **Long or asymmetric objects**: grip across the narrow width near the balance point so the object
  does not pivot or slip.
- **Hollow objects (cups, bowls, containers)**: when grasping by a rim or handle, the grasp point
  `(gx, gy)` is offset from the object center `(cx, cy)` by `dx = gx - cx, dy = gy - cy`. Account
  for that offset when placing the object center over a target `(tx, ty)` by aiming the grasp point
  at `(tx + dx, ty + dy)`.
- **Putting down and stacking**: lift high enough to clear obstacles plus any part of the object
  hanging below the grasp point, move horizontally at clearance height, descend straight down until
  supported just above the target surface, open the gripper, and lift straight up before moving
  sideways.
- **Insertions**: align the object's axis with the opening before the final straight descent and
  lower into the opening before releasing.
- **Pushing and pressing**: close the gripper, approach carefully, move in straight segments with
  `contact=True`, and verify visually after each step.
- **Pouring**: align the container opening over the target, tilt smoothly in stages using `roll`
  or `pitch`, wait (`robot.wait`) for transfer to complete, then return upright before placing the
  container down.
- **Dynamic scenes / turn-taking**: use `robot.wait(n)` and `robot.look(...)` to observe moving
  elements or wait for another arm to finish its turn when required by the task description.

Coordinating two arms:
- Each arm reaches its own side best. Before grasping, `dry_run=True` the placement pose with the
  same arm to avoid unnecessary hand-overs.
- When both arms are needed, keep the idle arm raised and clear of the active arm's trajectory and
  the head camera view.
- Batch related sub-steps in a Python cell when appropriate, checking `.ok` and `.holding` between
  critical transitions so failed grasps or blocked moves do not proceed blindly.
