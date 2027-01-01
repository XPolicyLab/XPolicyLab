# Part 2. The calls and how to use them

All calls are on `robot`. The {{n:native_count}} basic calls are `move`, `set_gripper`, `go_home`, `hold_still`, `outline`, `locate`,
`pixel_to_point`, `point_to_pixel`, `view`, `job`, `status`, `frame`, `camera_info` and `known_objects`; `robot` also has calls
made of these. Those that measure use no steps; those that move use the steps of the moves they make. `help(robot.<name>)`
describes each in detail.

Each result prints in a line or a few, with any problem at the front; its fields are also available to your code.

Each section lists its calls, the basic ones first, then gives the advice that goes with them.

## Perception (no steps)

- `robot.view(cams)` → ViewNote, `cams` being 'head' unless given, with the keywords `world`, `outlines`, `marks`, `grid`, `crop`,
  `zoom` and `tile`. You get the pictures the cameras show at this moment; `marks` draws pixels, `world` draws points of the world
  (an (x, y, z), `((x, y, z), 'label')`, a Located or a PointFix), `outlines` draws Outlines or Located.
- `robot.outline(cam, query, box=)` → list of Outline, best first. A `query` of words such as `'blue bowl'` returns each instance
  SAM3 gives a score over {{n:spec.SAM3_PRESENT}} (the default cut its publisher uses); a single pixel `(x, y)` returns what covers
  that pixel; clicks `[(x, y, 1), (x, y, 0), ...]` mark pixels on (1) and off (0) the object. `box=(x0, y0, x1, y1)` can be given
  by itself or together with a pixel or clicks, not with words.
- `robot.locate(target)` → Located: one object measured in 3-D - where it is, its top, its size, and the yaw to grasp it at. Its
  `target` is words, an Outline, `(cam, (x, y))`, or a Located to measure anew where it is now. By default (`cams='all'`) every
  camera in which it shows is used; a list such as `cams=['head', 'left_wrist']` keeps to those cameras, so you can drop one an
  arm covers or one the warning says disagrees, and an Outline or `(cam, (x, y))` target adds its own camera to that list. From
  one camera the height is a guess.
- `robot.pixel_to_point(cam, (x, y), on=)` → PointFix: the world point a pixel shows. `on` tells where to look for it: on the
  surface seen there (the default), at a height you know, or where a second camera sees the same point ("Points from pixels"
  below).
- `robot.point_to_pixel(cam, xyz)` → Projection; with a list of points, a list of Projection in the same order. `.xy` is the
  pixel, or None when the point lies outside the picture or behind the camera, and then `.inside` is False; `.depth_m` is how far
  in front of the camera it is, negative behind it. `.hidden_by` is 'left' or 'right' when that arm is between the camera and the
  point at its pixel or one pixel away, so that pixel shows the arm; None means no arm is, though other objects are not looked at,
  and next to a gripper (above all in its own wrist picture) the fingers are taken at their reported opening, so None is no
  promise there. The robot is drawn once per call: give all points to one call, and use `robot.camera_info(cam).project(xyz)` when
  the arms do not matter.
- `robot.job()` → JobInfo: the instruction and where each arm started (`.start['left'].at`, `.angles`); the
  steps used so far are in `status()`.
- `robot.status()` → RobotReport: steps used so far and, per arm, grasp point, angles, gripper, whether it holds something and
  its distance from the start pose. `robot.status('left')` → ArmReport of that arm alone: `.at`, `.angles`, `.R` (as in
  `hand_pose`), `.gripper` (opening 0..1), `.width_m` (gap between the pads), `.holding`, `.home_off_mm`, `.home_off_deg`.
- `robot.frame(cam)` → Picture: the live image as a numpy RGB array of shape ({{n:cameras.PICTURE_H}}, {{n:cameras.PICTURE_W}}, 3)
  for your own processing (colour checks, cv2), which also keeps `.cam`, `.step` and `.camera`, the CameraReport of the moment it
  was taken (a wrist camera moves with its arm). Arrays computed from it do not keep them.
- `robot.camera_info(cam)` → CameraReport of the camera as it is now: `.K`, the 3x3 intrinsic matrix; `.position`; `.R`, whose
  columns are the camera's axes in the world - x to the right in the picture, y up in the picture, z out of the back of the
  lens, so it looks along -z (`.forward`). `.project(xyz)` gives a pixel (x, y), or None, without drawing the arms; `.ray((x, y))`
  gives the start and unit direction of that pixel's line of sight. In formulas: with q = R.T @ (p - position), the pixel of p is
  x = K[0][2] + K[0][0] * q[0] / -q[2] and y = K[1][2] - K[1][1] * q[1] / -q[2], for -q[2] > 0.
- `robot.known_objects()` → list of Located: each object measured so far with its newest measurement, its age in steps
  (`.steps_ago`), the hands that have carried it and let go of it since (`.carried_since`: set down or handed over), and the
  hand holding it now (`.in_hand`, with `.moved_mm` it has been carried since). In a hand it travels with the hand; once a hand has let go
  of it, it is likely elsewhere now: measure it again. A push or a bump is not tracked.

**Points from pixels.** `robot.pixel_to_point(cam, (x, y))` returns the surface point under a pixel. Where the picture shows bare
table, that is the table top; else the surface matched between two cameras' pictures, if it has texture; else the measured object
outlined there. The PointFix names the source it used, lists the other under `also:` with the distance between the two, and
warns when they differ by more than a pixel there. `mm per pixel` is how far the point moves when the pixel is off by one.
- Something thin and flat can pass for bare table. For a point on it, pass `on=` the table height plus its thickness; with too
  great a height the point comes out too near the robot in the head camera's picture.
- `on=h`, a number, gives the point at height h on the pixel's line of sight: for any surface whose height you know already, such
  as a rim, a slot, or the table at {{m:facts.TABLE.height}}.
- `on=(cam2, (x2, y2))` names a second camera's pixel of the same point; both lines of sight are intersected and the PointFix
  gives their miss distance, and a miss of many pixels (compare `mm per pixel`) means two different points.

What these print (the numbers in these three lines are made up):
```
Located#5 'blue bowl'  lies on table (bottom +0 mm), centred at (0.164, 0.027, 0.789) ±4mm, top surface at z 0.812, measures 0.126×0.124×0.047 round, grip it at yaw any; from 2 views - head 0.95, right_wrist 0.89 seen 0.82 (objects 0.18)  keep_out ⌀126mm z 0.765–0.814
```
A Located's fields, in code: `.center` is the object's middle as (x, y, z); `.size` is length, width and height; `.top` is its
highest point; `.grip_yaw` is the yaw at which fingers pointing down close across the narrow side, or None for a round object,
which any yaw grips; `.on` names what it rests on and `.on_z` gives that support's height; `.err_mm` is how far off its position
may be; `.views` and `.masks` list the views and outlines used. `.keep_out` is the box that `move_around` and the paths stay out
of. It covers the footprint plus any rim or handle and reaches up to the highest the top may be when partly hidden, while grasps
still go by `.top`. A path is counted inside it only beyond the place error: the box is shrunk by that error, so a path is
stopped only once it is deeper inside than the printed box. An older box of the same label, or one whose middle is covered by a newer box, is still printed but no longer avoided. Three
fields build keep_out: `.top_err_mm` (the height one pixel is worth at the top), `.top_clear` (how high the top may reach where
part of it is hidden) and `.shape_mm` (how far a rim, shoulder or handle sticks out past the footprint). `.seen` gives, per view,
the share the picture shows and what covers the rest - `edge`, `robot` or `objects`; shift what covers it and measure again. Only
nearer objects measured in the same pictures count as `objects`; anything else in front is treated as seen. In the printed line,
each view is followed by the share of its outline the measurement explains, and by `seen` when not all of it is visible.
- In a Located's line, any warning (`⚠ 1 view (head): height guessed ... - ...`) stands between `Located#N 'label'` and
  `lies on`. Without a match the line says `NOT FOUND`, why, and the candidates seen; such a Located has no position, and its
  `.center` raises ObjectNotFound.
- The support in `.on` is `table`, the `Located#2` it is stacked on, or `held by left`: whichever of the table and the measured
  objects below it has the height nearest its bottom, with the gap (`table (bottom +N mm)`); `.on_z` is the support's height. On hollow objects such as bowls and cups, `top` is the height of the
  rim, and `round` marks a circular footprint. A held object (`is held by left`) prints no keep_out, and its `.keep_out` is None.

```
Outline#4 'blue bowl' in the head picture: 2549 pixels with score 0.87, centred near (390, 189), box=(362, 161, 422, 217)
PointFix (a surface matched across head and right_wrist): world point (0.152, 0.071, 0.812), from head pixel (385, 167)  (~2.5 mm per pixel)
```

### Advice: finding out where things are

All measurements use the pictures as they are NOW. Once an object has moved, its earlier position is out of date; `robot.locate(thing)`
re-measures the object, searching near where it was last seen. Rather than rely on an earlier picture, request a new one from
`robot.view()`; anything from a picture that you need later, write down in your own words.

Steps that work well, in this order:

1. **View.** With `robot.view('all', tile=True)` all three cameras come as one picture, next to each other; with
   `robot.view('head', grid=True)` pixel coordinates are drawn over it. To point at a pixel precisely, first zoom into its
   neighbourhood: `crop=(x0, y0, x1, y1)` with `zoom=3` in a `robot.view('head', ...)` call. Enlarged, finer pixel positions can be read than in the whole picture. The labels
   of an enlargement are full-picture pixels already, so pass on what you read.
2. **Outline.** Words find all matching instances, ranked best first: `robot.outline('head', 'blue bowl')`. Words select by looks; "left", "second" or
   "nearest" select nothing. Take the Outline whose centroid is right (`centred near` in its line, `.centroid` in code), or give a pixel on the object:
   `robot.outline('head', (x, y))`. Objects that touch come apart with clicks on and off each one, `[(x, y, 1), (x, y, 0)]`, or
   with a `box`. See an outline drawn before you rely on it: `robot.view('head', outlines=[m1, m2])`. On a long object one pixel
   may outline a single piece, a handle say; `robot.outline(cam, (x, y))` returns every outline SAM3 offers for that pixel, and
   the one to measure covers the whole object. The Outline that scores highest
   for the words is not proven to be that object: a low score, a strange place, a size it cannot have, or a centroid far from where
   it was last seen point to another object.
3. **Locate.** Pass `robot.locate` an Outline, words or `('head', (x, y))`: it searches the other cameras for the same object and
   combines the views by intersecting their lines of sight. With words as the target it measures the top-scoring match and lists
   the others as scored Outlines; measure the intended one if that was not it.
   When no instance scores above {{n:spec.SAM3_PRESENT}}, the Located is NOT FOUND and lists the best ones with their scores.
   With 1 view, the height, and with it the place along that camera's line of sight, is a guess: the warning says so, gives both
   readings (as tall as it is wide, and as deep along the view as it is wide beside it) and names a wrist-camera pose to measure
   from.
   Each Located gives its own error (`±`, `.err_mm`). Measuring uses no steps, and before either arm moves
   no arm covers anything.
4. **Locate again from above** when the Located's error (`.err_mm`), or a one-view warning, is larger than the precision the next
   step needs. Bring a wrist camera above the object and call `robot.locate(thing)`
   again; it combines the new view with the head camera's. The warning names the pose: of the pitches {{text:lookout_pitches}} (from straight down in
   steps of half the wrist camera's vertical field of view, while its whole picture still looks down), straight over the object
   or as far aside as the whole top stays in the picture, the one that leaves the most of it in view, with the camera just far
   enough off for the whole top to fit into the wrist picture: `robot.move(arm, (x, y, z), pitch=p, yaw=0)`.
   - The command in the warning is worked out by the measuring code from that grid: a pose this arm reaches, chosen for the most
     of the object left in view in the wrist and head pictures (an arm right over an object near the robot hides it from the
     head camera). For a big object it is farther off, so that the whole top fits into the wrist picture, and it says how much
     the robot would still hide.
   - An arm's wrist camera cannot see past what that arm's gripper is holding to the area below. So measure the destination of a held object
     before grasping it, or use the opposite arm's wrist camera.
   - After one hover a Located needs no second, unless it was moved. An object you put down ends up close to the release point,
     offset by how it hung in the fingers, so aim with that in mind and verify in a picture.
5. **Mark the target.** Ahead of any motion close to objects, check where the target falls in the picture. `robot.view('head', world=[(xyz, 'target')])`
   draws it, and `robot.point_to_pixel(cam, xyz).xy` gives its pixel.

**What the cameras miss.** Close to the robot, and underneath a gripper, the wrist cameras see nothing while they are in their
starting pose (they face forward along the table). From the head camera's viewpoint, an arm reaching over the table covers whatever is
under or behind it: raise the arm and shift it aside before measuring there. Measurements of objects in a gripper, or partly
covered by the robot, are poor, and the Located reports this; for an object in the hand, derive its position from the gripper
instead.

**Warnings.** Read each Located's ⚠ before you use it.
- `1 view (cam): height guessed` - if step 4 of 'finding out where things are' applies, move to the pose the warning names and measure once more.
- `the center and size may be off, as part of it is hidden: ... - take the left arm out of the head camera's view before measuring again`: in some picture the arm covers a part of it, and it may reach on further
  than its own error. `may go on past the picture edge ..., how far is unknown`: no picture shows past that side. When a measured object is not found again, the reason gives the share of its last place that each arm
  covers in each picture that shows most of that place.
- `the outlines may show different objects: only N% of one is explained by the shape`: follow the advice printed after it and view them side by side: `robot.view('all', outlines=[thing], tile=True)`.

## Moving (uses steps)

Motion calls block until the motion has finished. The two arms take turns: whichever is not moving stays put, and a gripper
that was closed keeps up its pressure. Moves go at the pace in Steps.

- `robot.move(arm, xyz, pitch=, yaw=, roll=, grip=, path='auto')` → MoveReport. Sends the arm so that its grasp point reaches `xyz` and the hand takes the given angles.
  `path`: 'auto' (the default) and 'line' both take the straight line only; where it cannot be followed, the refusal of 'auto'
  also says how far a joint swing would stray. 'swing' is any joint swing. `grip` ('open', 'close' or 0..1) begins as
  the move begins: good for opening on the approach, but release a held object with `set_gripper` after arriving.
- `robot.move(arm, by=(dx, dy, dz))` → MoveReport. Relative to the present place, or to `xyz` when that is given too.
- `robot.move(..., dry_run=True)` → MoveReport. A check only, nothing moves: whether it is reachable, the path, the steps, whether
  it would go into a measured object (`.goes_into`) and how close it comes to the other arm (`.other_arm_mm`).
- `robot.move(..., contact=True)` → MoveReport. For a press or push that is supposed to meet resistance: no `MoveBlocked`.
  `contact='stop'`: the same, slower (no joint turns more than {{rad.1:spec.SLOW_STEP_RAD}} in a step instead of
  {{rad.1:spec.SPEED_STEP_RAD}}), and the move stops at the first step where the hand lags more than a free arm would;
  it holds there, `.stopped` is set and the note gives the step, the lag and which way the arm was held. It may still press on
  what it met there: lift or retreat next. Carrying something, it may stop without meeting anything.
- On the way the grasp point may stray off the straight line, up to about {{mm:spec.OFF_LINE_USUAL_M}} (the largest in an
  offline model's sample; it can be more). `.off_line_mm` gives how far a straight move strayed, read at the end of each step.
- `robot.go_home(arm='both')` → HomeReport. Each arm is returned to its start pose by a joint swing, preceded by a rise when the hand is low; gripper openings are not
  touched. Each arm
  that moved is judged as a move is: `.blocked` (`.blocked_arms`, `.lag_mm`, `.free_mm`, `.force_n`, a note per arm); it raises
  no `MoveBlocked`. `dry_run=True`: nothing moves; `.steps` it would take, a note when the swing dips, `.goes_into` per arm.
- `robot.hold_still(steps)` → HoldReport. Both arms and grippers stay as they are for that many steps; a count below 1 raises
  ValueError, there is no upper bound, and the wait stops when the episode ends. Its
  `.status` is `robot.status()` at the end, so a check after a release or a drop needs no further call.
- `robot.hand_pose(arm)` → HandPose. Where a hand is: `.at`, `.angles`, and `.R`, whose columns are the pointing direction, the
  closing direction and the third axis.
- `robot.tool_tip(arm, offset_hand)` → (x, y, z). Where a point fixed in the hand is now; `offset_hand` is its offset from the
  grasp point in the hand frame (the columns of `.R`).
- `robot.move(arm, xyz, R=hand.R)`, or `pointing=(x, y, z), closing=(x, y, z)` (two perpendicular directions; the third axis
  is pointing × closing), in place of `pitch`, `yaw` and `roll`: the hand turned so that its axes are those columns, with no
  angles to work out. `check_chain`, `move_around` and `move_precisely` take them too. The fingers keep the given rotation,
  as when `roll` is given too; with only `pitch` and `yaw` the planner may instead take the hand turned half a turn about its
  pointing direction, by another way and number of steps. Take R from `hand_pose().R`, or write it to the thousandth at least
  (rounded to hundredths it is often refused as not a rotation); `pointing` and `closing` may have any length.

**How a move runs.** The grasp point goes straight. When the straight line cannot be followed, the move is not executed, and the
result says why and that a joint swing reaches the target on a curve, with how far that curve strays to the side of the line and
dips below its lower end: put in a waypoint so that every leg is straight, or accept the curve with `path='swing'` (the result, a
dry run too, then notes those distances), and `.goes_into` names a measured object the path enters. Unreachable poses get the same treatment; along with the reason, the result
suggests what would work (a different pitch, yaw or height, or the other arm). Sending identical numbers again would only repeat the refusal, so change the plan instead. A height
below the lowest at which the fingertips and the wrist clear the table at those angles is refused, and the result names that
lowest height. So is a move that would bring the arm's own links, or the two arms, into contact; when it is possible with the other arm
at home, the result names that arm (`.in_way`): send it home or move it aside first (not home while it holds something).

A move prints (made-up values):
```
{{text:example_move}}
```
Fields: `.ok` (reached, not blocked, `.closed_fully` false), `.reached` (the target within the pads: up to {{mm.1:spec.ARRIVED_AHEAD_M}} ahead of the grasp point towards the fingertips, {{mm.1:spec.ARRIVED_BEHIND_M}} behind it, {{mm.1:spec.ARRIVED_ACROSS_M}} across, and {{deg.1:spec.ARRIVED_DEG}}), `.blocked`, `.err_mm` and `.err_deg` (how far it ended off
the target: `the error is` in its line), `.lag_mm`, `.free_mm`, `.stop_mm` and `.force_n` (see BLOCKED), `.closed_fully` (the gripper had closed on something and reads closed fully, until its next command; `HomeReport` and `RouteReport` have this too), `.at`, `.angles`, `.steps`,
`.goes_into` (the measured object the planned path enters below its top, or None), `.other_arm_mm` (dry run: how close the two arms'
centre lines come).
- Unreachable: `MoveRefused` (`Move left NOT run — nothing moved`, the reason, `reachable instead: ...`). Nothing moved, and the rest of the
  cell does not run.
- `BLOCKED`: the arm ended further behind its command (`.lag_mm`) than a free arm lags there (`.free_mm`), or with a joint at its
  torque limit: it presses on something - an object, the table or the other arm. The BLOCKED note gives the lag, the estimated force
  at the hand (`.force_n`), which way the arm was held, the nearest measured object and the other arm's distance (or that it pushes
  the other arm), and any joint at its torque limit. Since the contact may have displaced or toppled an object, get a new picture before the next move. A joint
  at its torque limit once the arm has settled ({{rad.1:spec.STOP_CELL_RAD}} or more off its command; `.stop_mm` is that lag at the hand)
  raises `MoveBlocked` with the Move; the rest of the cell is skipped so that you can look. A smaller `BLOCKED` and `short of target`
  raise nothing, so test `.ok` where it matters.
- For moves meant to touch something - pressing, pushing, working a lever - set `contact=True`. Such a move goes on to its
  end and raises no `MoveBlocked` (a pose out of reach is still refused, and `contact='stop'` ends early), which leaves checking
  `.blocked` and `.at` to you. When an arm is held up from below, the note gives how many mm of the lag are
  upward and how high the fingertips are above the table.
- When the gripper reads closed fully after it had closed on something, the move still goes to its end; the note gives the reading
  now and how far apart the fingers were at the close.
- Further notes appear when the planned path dips into a measured object below its top, and, while something is held, they
  compare the grip width at closing with the width now.

- `robot.check_chain(arm, poses, variants=...)` → ChainCheck. Dry-runs every pose of a chain for each
  variant (`pitch`/`yaw`/`roll` replace, `dyaw`/`dxyz`... add) and returns the first variant that reaches all of them, with the
  steps of each. Without `variants` only the poses as given are tried; with `[{}, {'droll': 180}]` also the hand turned half a turn
  about its pointing direction, so that a held part shows its other side and the fingers swap places: the arm may reach
  that where it does not reach the first. Before settling on a grasp, an arm or a roll, check the whole chain
  (pick-up, hand-over, above the target, the final depth, the turn) and add up the steps; take the variant that reaches every pose
  with the fewest, and keep a reserve. Spend looks and measurements, which cost nothing, instead of exploratory moves.
- `robot.move_around(arm, xyz, pitch=, yaw=, roll=)` → RouteReport (`.ok`, `.legs`, `.notes`). Goes there without running into
  measured objects (a box wall, a standing object): the direct path if the planner's dry run finds it clean, else up - to the top
  of what it would hit plus the errors of its place and top plus the fingertips' {{mm.1:spec.TIPS_BEYOND}}, raised by how deep a leg still
  goes into a measured object and a dry run reaches it -, across and down, each leg dry-run first. The notes say how close the direct path
  comes to the other arm; `move_other=True` first sends the other arm home when it holds nothing. `dry_run=True` only plans. Use
  it for carrying too: route to a point above the place, then make the last descent yourself.
- `robot.move_precisely(arm, xyz, ...)` → MoveReport. Goes there and corrects what is left (a move counts as reached with the
  target within the pads, see `.reached`): corrections as long as each leaves a smaller error, while it is more than `tol_mm` off (default {{mm:spec.STANDS_M}}, how far off a settled arm stands) and they
  aim past the target by no more than `.stop_mm` in all. A hand held so that a joint reaches its torque limit raises `MoveBlocked`.
- `robot.retreat(arm, dist)` → MoveReport. Backs the hand `dist` m (yours to choose) out the way its last move came: after a
  `MoveBlocked`, and before anything else then, or after letting go beside something.
- After a BLOCKED move: `robot.retreat(arm, dist)`, then measure and `move_around`.
- `robot.rotate_hand(arm, degrees, about='vertical')` → RotateReport. Turns the hand about the vertical through the grasp point (+
  is counter-clockwise seen from above, - clockwise) or, with `about='pointing'`, about its pointing direction, in steps of at most
  {{deg.1:spec.ROTATE_STEP_DEG}} (one joint's travel in one step at its speed limit), each dry-run first; it stops at the first that cannot be reached, or when the hand
  lets go. How much and which way comes from the instruction.
- `robot.look_down_at(arm, xyz, height)` → MoveReport (uses steps). Moves that arm until its wrist camera looks down at `xyz`
  from `height` m above it (yours to choose: higher sees more, lower sees finer), with the yaw that reaches it in the fewest steps.

### Advice: carrying and putting down

- Lift, go across, then descend, high enough to clear all that is on the way. The clearance height is the sum of three parts: the tallest top
  beneath the route (box walls, objects standing or already placed), the depth the load hangs below the grasp point, and the
  measurement error of those tops. `BLOCKED` needs the arm to lag by more than `.free_mm`: what gives way with less force is pushed along without it.
- Go straight down until the object's bottom is on the surface it goes on (`robot.last_grasp(arm).release_z(surface_z)`
  gives that grasp-point height; `gap=` leaves the bottom that many metres above it), open, and lift straight up before any sideways move. Released higher, it falls and meets the
  surface with the speed of the fall, and the contact force, acting off its centre of mass, can turn that into rolling or
  tipping; pressed into the surface, it is still pushed on by the fingers while they open and lift, and the pads' friction can
  move it.
- Something was in the way when a put-down is reported `BLOCKED` short of the target - the hand, the arm or the load touched
  it - so let your code look at `.blocked` before it opens the gripper. From `.at`, calculate the height of the object's bottom. At its surface it has landed: open. Resting
  higher - on a rim, an edge or a peg - it would fall if released: keep the grip, lift a little, move it over and set it down
  again.
- When the instruction leaves the place open, set objects down free of contact and away from anything you still have to pick:
  opened, the fingers extend {{cm.1:half_open_m}} to each side of the grasp point (half of the full opening) and push whatever lies
  closer.
- Stacking: aim at the centre of the lower object. The load hangs from wherever it was gripped, so correct the target by any offset between
  grip and centre.
- Since the hand carries the object's orientation with it, the object ends up turned by the yaw change between grasp and
  release. So when the final orientation counts (lettering, a symbol, an arrow, a handle), the grasp yaw should follow from
  the heading the object needs at the end, and be chosen before the pick-up. Once it is released, look at a zoomed-in picture
  before doubting that choice.
- Where an opening (a cup, a hole, a slot, a holder) is narrower than an object's long side, the object goes in only with that
  side aligned to the opening's axis: tilt the hand to align it before the final descent, and release once the lower end is inside.
- A long object picked up lying flat stands upright once the hand's pitch is 90 lower than it was at the grasp (so level, if it
  was grasped from straight above). The end that lay toward the grasp's yaw heading (yaw 0: away from the robot) comes up, or with roll
  180 the other one. Should a particular end have to face up, let that decide the grasp, and before lowering the object in, check it in a wrist
  picture.
- A part held away from its centre of mass has a gravity torque about the grip that the pads' friction must hold, and the
  hand's accelerations, turning it included, add to that torque.

### Advice: two arms

- Each reaches its own side best; for the middle, try both with `dry_run`.
- Decide on the arm for picking and placing as one choice: dry-run the put-down pose with the picking arm before you pick
  anything up. A tilted or level hand reaches farther than straight down (see Reach).
- If the arm that holds it cannot reach the place, the object can change arms on a surface both reach (set down, then picked up with
  the other arm) or in the air (the other arm grips a free part, then the first opens and backs off along its pointing direction).
  In the air, once the first opens only the second holds it: read the second's Gripper line
  (`.holding`, `.width_m`) in an earlier cell.
- Keep the idle arm out of the other's path, of the camera views you need and of the objects.

## Gripper and grasping

- `robot.set_gripper(arm, opening)` → GripReport. `opening` takes 'open', 'close' or a number in 0..1: at 1 the pads are {{cm.1:spec.OPEN_GAP_M}} apart, and any value of {{n.2:spec.CLOSED}} or below squeezes.
  Or `set_gripper(arm, width_m=)` instead of `opening`: the pads that far apart, up to {{cm.1:spec.OPEN_GAP_M}}. With nothing between the fingers it does not
  squeeze; narrower than what is between them, the fingers still press on it.

A grip prints (made-up values):
```
{{text:example_grip}}
```
Fields: `.holding`, `.width_m`, `.opening`.
- `.holding` is True when the fingers stopped on something, False when open or closed fully, None when they stayed about fully
  open, that is blocked. Holding with a width close to the object's size is a grasp. `closed fully` is a miss, except for a part
  thinner than the {{mm.1:pads_at_reading_zero_m}} the pads still leave between them with the finger joints at their lower limit (closed fully):
  a wrist picture tells.
- An open that stops short of its goal says so in a note and raises nothing: how far the pads are apart now and were on what they
  held, and the fingertips' height above the table. Test `.opening` before moving away.

- `robot.list_grasps(thing)` → list of GraspChoice (each prints as `GraspOption`; no steps). Grasps from above of a measured object whose open fingers clear the
  measured neighbours (by each neighbour's own measurement error), for each arm that reaches: yaw, opening, and the grasp point,
  shifted when a neighbour stands close. Those whose open fingers leave less room beside the part than it is measured to come last and say
  both numbers. Its `.notes` name the other arm when it is in the way of more. Use its numbers in the routine "Picking up - from above" below.
- `robot.pick(arm, thing, lift=)` → PickReport (`.ok`, `.verdict`, `.lifted_mm`); `lift=` is required (0: none). In place of steps 1-3 of that routine, picks the object up with the
  best choice of `list_grasps`: a hand that holds something first opens where it is, dropping that part; then it rises when the
  hand is lower than the approach, opens to fit, approaches with `move_around`, closes, and says what the close did (`held`, `empty`,
  `blocked`) with the closed width next to the measured one, then lifts `lift` m (yours to give), or as far as the arm goes up from
  there: a note says how far that was, and `.lifted_mm` holds it (`.ok` is still True when held: compare `.lifted_mm` with what
  you asked before carrying).
  One grasp is tried; after an empty close the hand goes back up. Pass `option=` for another of the list.
- `robot.last_grasp(arm)` → GraspNote (prints as `GraspMemo`; no steps), or None. The hand's last grasp, recorded only by a
  `set_gripper` close that holds and by `pick`; a close made through `move(grip='close')` records nothing, and
  `move(grip='open')` does not mark it released. It gives the grasp point's
  height, the part's bottom then (the `.on_z` of the measured object under the hand), `.above_bottom`, and
  `.release_z(surface_z, gap)`, the grasp point height that sets the part's bottom on a surface. It is only as good as the
  measurement at the pick-up: measure the part before closing on it, so that its `.on_z` is known, and grasp it again after it has
  slipped in the fingers.
- `robot.note_grasp(arm, thing, bottom_z=)` records a grasp by hand (no steps); use it, or grasp again, after the part has slipped
  in the fingers, and after a close made with `move(grip='close')`.

- `move_around` and `list_grasps` only see measured objects: before moving, measure what stands near the hand's way and near what
  you pick.

### Advice: picking up

From above:
1. Move over it, pointing down with `yaw=thing.grip_yaw`, with the open fingers clear of its top and of its neighbours (`pick`
   comes down from where the fingertips clear the top by the errors of its place and top and {{mm.1:spec.FREE_LAG_MOST_M}}, the most the arm is off), and open on the way (`grip=`, a gap wider than the object; this is cheaper than a
   gripper call of its own). Measure it again from there.
2. Go straight down to the grasp height that measurement gives: {{mm.1:spec.GRASP_BELOW_TOP_M}} below its top (the pads' reach back towards the wrist), never lower than
   {{mm.1:spec.GRASP_ABOVE_BASE_M}} above what it stands on (the fingertips' reach), nor than {{cm.1:lowest_down_m}} above the table pointing
   straight down (the lowest the grasp point goes; `pick` and `list_grasps` keep to both).
3. Close; the Gripper line tells whether it holds. Then raise it vertically (in `pick`, by `lift=`), and use a picture or
   `robot.locate(thing)` to confirm the object is in the hand.

Otherwise:
- Standing, from the side: possible where it fits between the open fingers ({{cm.1:spec.OPEN_GAP_M}}) at the grasp height. Two ways
  in: the hand level or tilted, coming along the pointing direction from clear of it; or the hand level and pointing at it,
  first above its top, then a straight descent with one open finger passing on either side.
- Long: grip across the long side (what `grip_yaw` gives). Objects fall under gravity (only the arms' own is switched off) and
  the fingers hold a part by friction alone: gravity's torque about the grip is the part's weight times the horizontal distance
  from the grip to its centre of mass, so the farther the grip from the centre of mass, the more the part tends to turn in the
  fingers.
- Hollow (an open container): by the wall, if there is room inside - one finger in, one out, grasp point at least the pads' reach
  back towards the wrist ({{mm.1:spec.PAD_BEHIND_M}}) below the rim, where both pads hold the wall. Where the body fits the opening and it matters
  how the thing sits after release, grip the body across instead.

## Flat objects and rows of slots

- `robot.planar_pose(thing, cam=None)` → PlanarPose (prints as `FlatPose`; no steps). A flat object's pose from its own outline. The outline is carried
  onto the object's top plane and onto the plane it stands on, so that the side walls of a slanted view cancel. `cam` defaults to
  a view with no robot in it, then the steepest; words or an Outline (with `z=` for its top) work too. `.center`, `.heading_deg` (its
  long side, from +x, counter-clockwise, mod 180), `.pointing_deg` (along its best mirror axis, which may lie across the long side, toward the side that reaches farther), `.scores` (how much of the
  footprint lies on itself turned half a turn, a quarter turn and by the worst turn (high too when round), and mirrored: 1 is a perfect match), `.length`, `.width` (along/across the
  heading), `.grip_yaw`, `.gsd_mm` (one pixel at the object), `.robot_share`, `.turn_to(h, symmetry)`, `.error_to(xy, h,
  symmetry)`, `.marks`. A flat object's heading comes from here and not from `locate` (`.grip_yaw` is not a heading). Decide its
  symmetry (360, 180, 90, or 0 = round) from `.scores` before comparing headings, and pass it: `p.turn_to(target, symmetry)` takes
  the nearest equivalent turn. Check a doubtful outline with `robot.view(cam, world=p.marks)`.
- For `planar_pose`, a steep wrist view (`look_down_at`) measures finer than the head camera (compare `.gsd_mm`).
- `robot.fit_slots(items, rows=None)` → SlotLattice (prints as `SlotGrid`; no steps): `.slots` with `.i`, `.j`, `.xyz`, `.observed`; `.at(i, j)`, also
  beyond those seen; `.nearest(xy)`; `.pitch`; `.rms_mm`; `.off_mm` (each given point's distance from its slot). Fits a row or
  grid of equally spaced slots (holes, cups, pads, cells) to measured positions - Located, Outlines, PlanarPoses or (x, y, z) points,
  one per slot you see. Spacing and direction come from the points; missing slots in between are filled in. For rows of holders,
  fit the slots you can measure and target `g.at(i, j)` instead of judging each by eye.
- `robot.check_slots(grid, samples=1)` → SlotChecks (prints as `SlotStates`; `.floor`; no steps). Per slot the top found there and how far it rises over
  the floor (`.rise_mm`), from measured tops: measured objects standing on it and the surface `pixel_to_point` finds at its pixel
  (`samples=5`, or any number above one: also four points around the centre, half the radius out). The floor is the lowest slot unless `floor=` is given (the height an empty
  slot's bottom reads, not the table under the holder). Compare each `.rise_mm` with what you expect: none for an empty slot, the
  measured height of what goes in for one seated, more for one resting on the rim. After each placement (measure first what you
  placed) it tells the state without spending steps.

### Advice: pushing, pressing, turning

- **Push** with `contact=True`, and measure after each push. The higher the push acts and the narrower the base, the more the push's torque about the far bottom edge can exceed the weight's and tip the object rather than slide it.
- **Press** using the closed gripper aimed down over the centre: go straight down with `contact=True`, then retract straight
  up until clear. How far the hand goes is set by the contact: a BLOCKED Move prints the lag (`.lag_mm`) and the estimated force
  at the hand (`.force_n`), and a joint reaches its torque limit at the lag `.stop_mm`. Count the presses and keep to the number the instruction asks for.
- **Turn** a held object high above everything else, through a new yaw (or roll). The wrist's range is {{deg:wrist_turn_deg}} to each side of its
  centre position, and `dry_run=True` tells you in advance whether a given turn fits.

## Watching the scene

- `robot.save_view(cams='head')` → SavedView (prints as `Snapshot#N`; no steps, except {{steps:spec.NOISE_HOLD_ACTIONS}} held still the first time a camera is used, to measure its
  picture noise; `compare_views` and `check_stayed` only use cameras a snapshot already holds, so they never pay this). Keeps the current pictures, with camera and hand poses, for later comparison; `'all'` = the three cameras.
- `robot.compare_views(since=snap)` → ViewDifference (list of ViewRegion; no steps). What changed in the pictures since a snapshot
  (by default the latest), without outlines. A pixel has changed when it differs by more than that camera's noise between two
  still frames explains, and a region counts when it covers at least a {{mm.1:spec.CHANGE_SIDE_M}} square at its depth. Each region `left` (the picture before
  differed more from its surroundings), `arrived` (the picture now does) or `changed` (neither, or no surroundings), with both differences, and with the world point under
  it. The hands' envelope is left out, and a region where a hand moved is flagged. `near=(x, y), radius=` (both needed) limits it
  to a disc of the table; `.marks` go to `view(world=...)`. Compare only pictures of cameras that did not move, and park the hands out of the
  way for a clean result.
- To verify without outlines: `snap = robot.save_view('all')` before you act, `robot.compare_views(snap)` after. Expected are a
  region that `left` where you picked and one that `arrived` where you put it down; any other change (something knocked over,
  dropped) shows as well.
- `robot.wait_until_still(cams='head', max_wait_steps=n, every=m, quiet=k)` → StillReport (`.still`, `.steps`; uses steps). Waits in chunks of
  `m` steps until the pictures have not changed for `k` reads in a row, at most `n` steps (all yours to give;
  `near=`, `radius=` to watch one place). Use it after a release, a drop, or while something else acts, instead of a fixed wait.
- `robot.check_stayed(thing, since=snap)` → StayReport (`.stayed`, `.shift_m`, `.after`; no steps). Measures it again and says
  whether it stayed: the horizontal shift of its centre (`.shift_m`) within the two measurements' own errors added (`margin=` sets it; without reported errors and without
  `margin=`, `.stayed` is None, unknown). Given a snapshot taken when it was measured, it also reports how much of its outline
  changed in the pictures (`.changed_share`). The height change does not count; it is reported in `.dz_m`. Act on a
  re-measurement only when this backs it.
- `robot.list_objects(['red block', 'block', 'cup'], cams='head')` → ObjectList (prints as `Census`; list of ListedObject: `.id`, `.label`, `.thing`,
  `.center`, `.state`; no steps). Every object any of the phrases finds, one entry per physical object: the outlines of one object
  are grouped, measured once each and merged in world coordinates. The label is the one with the highest summed score, all scores
  are in `.votes`; the objects are remembered in `robot.object_log` under stable ids. With several objects, call it once per round
  instead of many `outline`/`locate` calls.
- `robot.object_log`, `robot.update_log(things)`, `robot.log_state(id, 'placed', at=thing)` → ObjectLog (prints as `Memo`) / LogEntry (`.state`,
  `.fails`, `.history`; no steps). The episode's memory of objects. Each `list_objects` (or `update_log` of measured objects) marks
  them `seen` in place, `moved`, `new` or `missing`; `log_state` sets a state of yours (`'placed'`, `'failed'` counts a failure,
  `'done'`, ...) and, with `at=`, where it is now; `robot.object_log.by_state('failed')`. After each place call
  `robot.log_state(id, 'placed', at=new_thing)`, after a miss `robot.log_state(id, 'failed')`; do not handle again what
  `robot.object_log` shows placed, and change the approach for what keeps failing.

## Errors

**Errors** are Python exceptions whose message says what to change. `ValueError`: bad or impossible arguments, nothing happened.
`MoveRefused`: a move that cannot be done, nothing moved. `MoveBlocked`: a move that ran and ended with a joint at its torque limit;
the message is the Move. Further `ObjectNotFound`, and `RobotFault`, also raised on its own, whose kinds are
`MoveRefused` and `MoveBlocked`. The session knows all these names. If you have a fallback, wrap the call in
try/except; for a pose you are unsure of, a `dry_run=True` call returns a report instead of raising.

### Advice: checking, and what to do after a failure

- Confirm that each important step worked before starting the next one. A step did not go to plan when its Move or Gripper line
  shows `BLOCKED`, `short of target`, `closed fully` (unless the part is thin) or any note. Where things ended up after a grasp, a
  placement or a push is shown only by a picture taken after it, so look or measure again.
- One cell may hold several motions as long as the code checks each result before the next and stops the plan on a failure,
  for instance by testing `if not g.holding: print('missed'); ...` before lifting. If the part's width is known, compare `g.width_m` with the measured size,
  each with its error. Some failures end the cell by themselves: a move that cannot be done (`MoveRefused`) and one that ended BLOCKED
  with a joint at its torque limit (`MoveBlocked`).
- When something fails, find the cause in the pictures and the report lines. Typical causes are fingers that closed next to
  the object, an object that slid out, a blocked arm, or a target measured from one view. Change whatever caused it: position,
  angle, height, opening or arm. The same numbers will fail the same way; state the change you will make, and why,
  before you retry.
- An object that fell or toppled can still be used: locate it, measure it again and carry on. Should repeated, varied attempts to
  regrasp it fail, set what it still contributes against the steps that the remaining work requires.
- Pace: the step limit is not shown, so the episode can end at any step. Spend steps only on motions that serve the instruction,
  avoid needless waits and repeats, and once a part of the instruction holds, protect it instead of risking it on optional work.
