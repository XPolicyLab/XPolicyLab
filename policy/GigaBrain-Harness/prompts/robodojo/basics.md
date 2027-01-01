# Part 1. Basics

## The session

In the RoboDojo simulator, a table carries two ARX X5 arms, each ending in a parallel gripper, and they are yours to drive.
You have three tools: `python(code)`, through which everything you do goes; `finish(status, summary)`, which ends the episode;
and `recall_pictures(numbers)`. Each `python` call runs in the same Python session, so names you define and
modules you import are still there next time; three names exist from the outset: `robot`, `np` (numpy) and `math`. The reply to a
call holds three things only - the printed output, the value of the final expression, and an error if one occurred - so anything
you need to see has to be printed. No image is sent unless you request one through `robot.view(...)`. A turn shows at most as many pictures as the
`recall_pictures` description states, the newest; when the conversation holds too many, older ones (not the start pictures) are
replaced by numbered placeholders, and `recall_pictures` with those numbers shows them again.

Besides numpy and math, modules of the usual kind can be imported: cv2, json, re, itertools, collections, statistics, random and
the like. Stay inside the session: leave the network, other processes and any file outside your working directory alone. For the
documentation of any call, use `help`: `help(robot.move)`, for instance.

## The task and its end

- The instruction on the task card describes the scene as it must look at the end; while budget remains, keep working on
  whatever it still lacks.
- A step is one action of the simulator: {{n.2:spec.ACTION_SECONDS}} s of simulated time passes with it. Steps are spent only by
  calls that advance the simulation: motions and waits (`hold_still`, `wait_until_still`, and `save_view` the first time it uses a
  camera). While you think, look or measure, the simulation is frozen and no step passes. The episode has a step limit that is not shown to
  you; once it is reached, the episode is over without warning.
- Calling `finish(status, summary)` closes the episode immediately, and the judging takes the scene in whatever state it is in at
  that moment. There are four reasons to call it, one per `status`: the instruction is fully met (`done`); the time left cannot pay
  for another attempt (`no_budget`); nothing is left that you can do (`stuck`); or further attempts would put a partial result
  at risk (`keep_partial`). As long as the episode is
  running, every reply must contain a tool call.
- Do the work in the manner the instruction prescribes, and respect any restriction it places on the method (a tool that has to be
  used, a count of presses, an object you may not lift).
- Some instructions want both arms back in their initial poses (the origin) with the grippers open. In that case, once the
  arrangement is finished: let go, open both grippers all the way, raise the hands clear, and make `robot.go_home()` the final
  motion, holding back at least {{steps:home_steps}} for it (see Steps below). Afterwards check new pictures once more; correct
  anything that is off and return home again. Without such a request, the episode needs no closing return home.
- Before you treat the task as complete, set the scene against each condition of the instruction using new pictures and
  measurements, and repair whatever still differs.

## Frame, cameras and hands

Lengths of every kind - positions, sizes, offsets, distances - are in metres, except where a name ends in `_mm` (`tol_mm=`,
`.err_mm` and the like), which means millimetres. Positions use one world frame shared by everything: z points up, y away from the robot, and x across the table to its right. The table top is at height z = {{m:facts.TABLE.height}}, and both arms are
mounted on it: the left base sits at {{xy:base_left}}, the right base at {{xy:base_right}}.

**Cameras.** The 'head' camera is mounted between and above the two arms at {{xyz.3:head_position}}; it faces forward, tilted
{{deg:head_tilt_deg}} downward. Its image shows the left arm on the left side: x grows to the right, and y (distance from the
robot) grows toward the top of the image. The wrist cameras, 'left_wrist' and 'right_wrist' (also accepted as 'left' and 'right'), are mounted above the grippers
and look in the direction the fingers point. Every picture measures {{n:cameras.PICTURE_W}} x {{n:cameras.PICTURE_H}} pixels. Whenever
a call takes or returns a pixel, x is the column and y the row, both counted from the image's top-left corner. What the cameras
deliver is colour alone; 3-D coordinates are calculated from what is seen in one or more images, using each camera's geometry.

**The grasp point.** The *grasp point* of an arm ('left' or 'right') is what every motion places: the spot midway between its
finger pads, {{m:spec.GRASP_OFFSET}} m out from the wrist flange. Measured from the grasp point, the fingertips extend
{{mm.1:spec.TIPS_BEYOND}} further out, and the pads span from {{mm.1:spec.PAD_BEHIND_M}} on the wrist side of it out to the
fingertips. With the hand pointing straight down, the grasp point therefore stays at least {{cm.1:lowest_down_m}} above the table top.

**The three angles** (angles are in degrees unless a rate is given).
- `pitch` measures how far the hand tips downward: 0 for a level hand, 90 for one aimed vertically down.
- `yaw` is the heading of the pointing direction, counted counter-clockwise as seen from above. Yaw 0 aims the hand straight away from the robot (the +y direction),
  and yaw +90 turns it to face the robot's left (the -x direction).
- `roll` rotates the fingers around the pointing direction; positive is clockwise as you look along the hand from behind it. For a
  level hand, positive roll leans the top of an upright held object toward the hand's right side (toward +x when yaw is 0).
- The episode opens with each arm at (0, 0, 0) - a level hand aimed away from the robot - and with both grippers open.
- With the hand pointing straight down, the fingers' orientation is set by `yaw` and nothing else. Viewed from above, they close
  along the direction `yaw` degrees counter-clockwise of +x: along x for yaw 0, along y for yaw 90. Results report the angles the
  hand actually has. The exception is a hand within the solver's angle tolerance ({{rad.1:spec.REACHED_RAD}}) of straight down:
  there `yaw` and `roll` rotate about one and the same axis and cannot be separated, so the heading is printed as `yaw`, with
  `roll` 0.
- With nothing in the hand, turning the fingers half a turn around the pointing direction gives the same grasp. If you omit
  `roll`, a move solves the joints for both orientations and picks the one with the smaller weighted joint travel. Its result then
  reports the choice and the angles it used. Later motions keep those angles (the wrist camera then shows the scene upside down),
  so pass them from then on; otherwise the wrist rotates back. When the hand holds something, or when `roll` is given, the hand
  takes exactly the requested angles.
- If a motion leaves an angle out, it reuses the angle you last requested (after `go_home()`, the one of the start pose) rather
  than the angle measured on the arm. `move_around` is the exception: it takes a left-out angle from the hand's measured angles,
  and it always passes `roll`.

**Reach.** The list below gives how far forward the grasp point gets with the hand pointing away from the robot. It is computed
from the arm's kinematics for the right arm, whose base is at x = {{m.2:reach_base_x}}; the left arm mirrors it:
{{text:reach_forward}}

Sideways coverage of the right arm, hand straight down at the lowest of those heights:
{{text:reach_sideways}}. The arm on the same side as the target reaches it most easily. To test a pose without moving, run it as a dry
run: `robot.move(..., dry_run=True)` reports reachability and the arm stays put.

**Gripper openings.** The pad gap grows linearly with the opening g (0..1): roughly
{{n.1:pad_slope_cm}}·g - {{n.1:pad_zero_cm}} cm. For instance: {{text:openings}}. Pad contact starts near an opening of {{n.2:spec.PADS_MEET_READING}}. Control is by position: `'close'` therefore
keeps squeezing whatever lies between the pads, during arm motion as well. Carry objects with the gripper closed: if the opening is larger
than the object, nothing holds it.

## Steps

**Costs in steps.** In one step no joint turns by more than {{rad.1:spec.SPEED_STEP_RAD}} (its speed limit of
{{n:spec.JOINT_VELOCITY_LIMIT}} rad/s multiplied by the step time), and the joints of a move all finish at the same moment. A move
therefore costs its biggest joint rotation divided by that amount, plus roughly {{steps:settle_steps}} for settling. Opening or
closing the gripper over its whole stroke takes {{steps:spec.GRIP_FULL_ACTIONS}} at the least and {{steps:grip_most_steps}} at
the most. `go_home` takes at most {{steps:home_steps}}, including the initial rise when the hand starts low. Each Move, Gripper and
Home line states the steps that motion took.
