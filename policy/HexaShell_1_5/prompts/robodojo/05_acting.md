# 5. Moving and handling objects

**Program a whole phase in one cell.** Group independent measurements. For repeated work,
define and call a function in the same cell, then reuse or revise it. Branch on motion results
and, when needed, pixels from `robot.image(cam)`. Remeasure objects that may have moved.
If progress stalls or a result needs interpretation, stop the sequence, print the key readings
and use `robot.look()` for any views you need in the next reply.

When using `dry_run`, try the most promising distinct paths first and stop once a feasible
path meets the task constraints.
Treat a chain of checks from approach to placement as one path.
For an angle or a height in reach, ask `robot.reach` once instead of trying dry runs one by one.
If none works, use the failure details to revise the approach before trying again.

How motions run:
- `goto` plans the whole motion before anything moves. The plan knows the arm's reach and the table,
  not the objects or the other arm. Near objects use straight lines (`path='line'` insists on one). On a
  joint swing the grasp point leaves the straight line, and the result says how far; whatever stands
  there gets swept along. To cross the table, lift first.
- A pose that cannot be reached is not executed: the message says why and lists what is reachable near
  it, if anything is (another height, pitch or yaw, the other arm). Change the plan rather than
  resending the same numbers.
- The arm does not stop when it meets something. `BLOCKED` means that it was held back - by an
  object, the table or the other arm - and it goes on pressing until that arm's next `goto` or `home`.
  In a press, a push or an insertion that is part of the job, but it does not show that the press or the
  insertion went all the way: the hand, its camera or its load may have met something beside the target.
  Anywhere else, look at what it did to the scene.
- Only one arm moves at a time, except in `robot.home()`; the other holds its pose, and a closed gripper
  keeps squeezing.

The gripper:
- It is position-controlled: `'close'` squeezes whatever is between the pads and keeps squeezing
  while the arm moves. An opening wider than the object does not hold it.
- After closing, `.holding` and `.width_m` say whether the fingers stopped on something and how wide
  it is there. A width unlike the object's means that they hold another part of it, or something
  else. They close fully on nothing, and also on cloth, paper and other thin things: `.tips`, or a
  picture, tells these apart.

Handling objects:
- **Picking up from above.** With `pitch=90, yaw=thing.grip_yaw` the hand points straight down and the
  fingers close across the object's narrow side. Open wider than the object, line up above it and go
  straight down until the pads are beside it and the fingertips still clear what it stands on. Close,
  lift, and see whether it came along.
- **From the side.** What stands tall can also be gripped by a level or tilted hand that comes in
  along its pointing direction, or down over the object with one finger on either side.
- **Balance.** Grip near the centre of mass: a load held far from it turns in the fingers.
- **Hollow things** can be gripped by the wall, one finger inside. The object then hangs to one side
  of the grasp point: allow for that offset where you put it down.
- **Carrying.** What hangs below the grasp point has to clear everything on the way as well.
- **Putting down.** Go straight down until the object rests on the surface or is just above it, open,
  and rise straight up before moving sideways.
- **Turning.** A held object turns with the hand: from the grasp to the release it turns by as much
  as the hand does. When it matters how it ends up - which way it faces, which end is down - see in an
  enlarged picture which end or side is which, and work back from the end you want to the grasp. A
  chain of dry runs shows whether one arm can do the whole turn, and its `down_at_grasp` which side will be
  down (section 3).
- **Into an opening.** Line up the part that goes in with the opening, lower it inside, and only then
  let go.
- **Pushing and pressing.** Close the gripper first, move in straight lines, a little at a time, and
  look in between.
- **Things that move by themselves** (a conveyor, a rolling object, another robot arm):
  `robot.wait(n)` lets time pass without moving the arms.

The two arms:
- Each arm reaches its own side best. What one arm cannot reach, the other may; an object can change
  hands in the air, or be set down where both reach it.
- Keep the arm that is not working out of the other one's way and out of the camera views you need.

Several motions can share a cell when the code tests the results between them (`.ok`, `.holding`), so
that a step that went wrong ends the plan.
