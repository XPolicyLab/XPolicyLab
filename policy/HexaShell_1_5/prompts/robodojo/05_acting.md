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
- `goto` plans the whole motion before anything moves. The plan knows the arm's reach, the table and what
  stands fixed on it, not the objects or the other arm. Near objects use straight lines (`path='line'` insists on one). On a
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
- `goto` moves one arm while the other holds its pose, and a closed gripper keeps squeezing. `robot.both`
  moves the two arms in the same steps. Use it wherever neither motion has to wait for what the other one
  shows: to bring both wrist cameras to their views, to bring the second hand near while the first lifts or
  turns an object, to let go and leave with one hand while the other goes on, to send one arm home while the
  other works, to carry, fold or close both grippers together.
- Every motion runs at one pace: along a line at most 2.5 cm and 8 degrees a step. Turning a hand by 90 degrees takes as
  long as moving it 30 cm, so prefer grasps and views that turn it little. A motion returns once the arm
  stands still: a `wait` after it changes nothing and uses steps. What is held firmly follows the hand at this
  pace: carry it in one motion rather than in many short ones.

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
- **A grip that holds.** Both pads should lie flat on the object, on two parallel faces near its centre of
  mass. At an end, or on teeth, a rim, a corner, a round or a tapered part, they touch only a little of it, and
  it turns or slides in the fingers with every move until it is lost. The wrist picture shows it after the lift:
  what sits firmly has not shifted there since the close. Thin things (cloth, a coin, a card) belong deep
  between the pads: held by the fingertips alone they slip out on the way, so close on them again, deeper,
  before you carry them. When an object is to change hands, the first hand takes the middle and leaves free the
  end that the second one needs.
- **Hollow things** can be gripped by the wall, one finger inside. The object then hangs to one side
  of the grasp point: allow for that offset where you put it down.
- **Carrying.** What hangs below the grasp point has to clear everything on the way as well. Bring it into a
  container over the side where the rim is lowest, not over a raised flap, lid or handle: what catches there
  is torn out of the hand or drags the container along.
- **Putting down.** Go straight down until the object rests on the surface or is just above it, open,
  and rise straight up before moving sideways.
- **Turning.** A held object turns with the hand: from the grasp to the release it turns by as much
  as the hand does, and the edge or end that a hand coming from above holds ends up on top. When it matters
  how it ends up - which way it faces, which end is down - see in an enlarged picture which end or side is
  which, name them with `robot.mark`, and work back from the end you want to the grasp: a chain of dry runs
  shows whether one arm can do the whole turn, and says where the named points will be and which side comes
  to the bottom. Where the grasp that is easy to reach brings the wrong side up, it is the wrong grasp: hold
  another edge, or let the other hand take the thing over.
- **Into an opening.** Only the object goes in: the hand and its camera stay above the rim (`the hand itself`
  in the results), or tilt the hand until they do. What is longer than the opening is wide goes in end first:
  turn it on the way. Line up the part that goes in with the opening, lower it inside, and only then let go.
- **Pushing and pressing.** Close the gripper first, move in straight lines, and look in between. A stroke
  of a few millimetres takes as many steps as one of two centimetres. What turns about a hinge - a lid, a
  flap, a lever - moves on an arc: push its free edge at a right angle to its face and follow the arc in short
  lines. A push straight along shoves the whole thing away instead; hold it with the other hand where it is light.
- **Striking and tapping.** A slow touch that feels for the height is a measurement, not the stroke: go back
  up, then strike in one motion from above through the point of contact, and lift off again.
- **Things that move by themselves** (a conveyor, a rolling object, another robot arm):
  `robot.wait(n)` lets time pass without moving the arms.

The two arms:
- Each arm reaches its own side best. What one arm cannot reach, the other may; an object can change
  hands in the air, or be set down where both reach it.
- Keep the arm that is not working out of the other one's way and out of the camera views you need.

Several motions can share a cell when the code tests the results between them (`.ok`, `.holding`), so
that a step that went wrong ends the plan.
