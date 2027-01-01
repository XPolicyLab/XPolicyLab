# 3. The `robot` API

Cameras are named 'head', 'left_wrist' and 'right_wrist' ('left' and 'right' work too). Arms are
'left' and 'right'.

Motion - uses steps; each call returns when the motion is done:

| call | what it does | returns |
|---|---|---|
| `robot.goto(arm, xyz, pitch=, yaw=, roll=, grip=, path='auto')` | moves the grasp point to `xyz` with those angles; `path`: 'line' goes straight, 'swing' turns the joints straight to the pose (the grasp point moves on a curve), 'auto' goes straight and, where there is no straight line, swings; `grip` ('open', 'close' or 0..1) starts as the move starts | Move |
| `robot.goto(arm, by=(dx, dy, dz))` | moves relative to where it is (with `xyz` too: relative to `xyz`) | Move |
| `robot.both(left=dict(...), right=dict(...))` | moves both arms in the same steps, which takes the steps of the longer motion, not their sum; each dict holds `goto`'s arguments (`xyz`, `by`, `pitch`, `yaw`, `roll`, `grip`, `path`), or only `grip` for that gripper alone; `'home'` instead of a dict sends that arm home | Both: `.left`, `.right` (Move, Grip or Homing), `.ok`, `.steps` |
| `robot.goto(..., dry_run=True)` | only checks: reachable or not, path and steps; nothing moves. `dry_run=` the result of an earlier dry run checks from where that one leaves the robot, as though it had run | Move |
| `robot.gripper(arm, opening)` | 'open', 'close' or 0..1 (1 = 8.9 cm between the pads) | Grip |
| `robot.gripper(arm, opening, dry_run=True)` | only plans it (`dry_run=` an earlier dry run: from where that one leaves the robot); after a planned close, the dry runs that go on from it carry what it is to catch; nothing moves | Grip |
| `robot.mark(arm, tip=(x, y, z), lid=(x, y, z))` | names points on what the hand holds, or on what its next close is to catch; from then on each of its Moves, dry runs that carry it included, prints where they are, supposing the thing does not slip; the other hand takes them over with the thing. Uses no steps | Marked |
| `robot.home(arm='both')` | swings back to the start pose, both arms at once, after a straight lift of up to 6 cm when low; grippers unchanged; never refused | Homing |
| `robot.wait(n)` | holds everything still for n steps (n <= 200), for things that move by themselves | Waited |

`goto` checks that the arm reaches the pose and that its way there is clear of the table. It does not look
at objects or at the other arm. `both` checks each arm the same way, and that the arms keep apart; when one of
them cannot go, neither moves. `home` says in a note when its way was not clear of the table.

Seeing and measuring - no steps used:

| call | what it does | returns |
|---|---|---|
| `robot.look(cams='head', grid=, marks=, masks=, crop=, zoom=, tile=)` | attaches the current picture(s) to this call's result (see section 4) | Picture |
| `robot.find(cam, 'red cup')` | outlines what the words describe, best first, at most 8 | list of Mask |
| `robot.find(cam, at=(x, y))` | outlines the object under that pixel | list of Mask |
| `robot.find(cam, points=[(x, y), ...], labels=[1, 0, ...])`, `box=(x0, y0, x1, y1)` | outline from several points (1 = on the object, 0 = not on it) or a box | list of Mask |
| `robot.measure(target)` | 3-D position, top, size and grasp angle of one object; `target` is words, a Mask, `(cam, (x, y))`, or a Thing measured before | Thing |
| `robot.to_world(cam, (x, y))` | the world point seen at a pixel; `z=` or `pair=(cam2, (x2, y2))` (section 4) | Spot |
| `robot.to_pixel(xyz, cam)` | where a world point appears in a camera's picture, or None | (x, y) |

Reading - no steps used:

| call | what it gives |
|---|---|
| `robot.task` | instruction, steps used, start poses, the end state in your skill |
| `robot.state()` | both arms: grasp point, angles, gripper, holding, distance from the start pose; steps. One arm: `robot.state().left` - `.at`, `.angles`, `.gripper`, `.holding` |
| `robot.image(cam)` | the current picture as an RGB numpy array (480, 640, 3) |
| `robot.camera(cam)` | a camera's focal length, centre and pose now |
| `robot.things` | every object measured so far (the latest measurement of each) |
| `robot.reach(arm, xyz, pitch=, yaw=)` | the angles that reach a point (per pitch the yaws, at roll 0) or, with `pitch` and `yaw` both given, the heights over that x, y; the end pose only, not the way there. `.ok`, `.reaches` ([(pitch, yaw, roll)]), `.steepest`, `.heights` ([(lowest, highest)]) |

Results print as one line or a few; `BLOCKED`, `short of target`, `⚠` and the notes below the line mark
what is out of the ordinary. Their fields can be used in code:

```
Move left: at (0.112, -0.083, 0.861) pitch 90 yaw 12 roll 0  ±1 mm 0°  14 steps (line)  lowest z 0.848 (fingers)  [14 steps used]
```
`.ok` (reached, not blocked, not dropped; of a Grip: opened or closed as told, `.holding` says whether it caught
something), `.reached` (within 1 cm and 5° of the target; `±1 mm 0°` is
what was left to it), `.blocked`, `.lag_mm` (how far the grasp point ended behind its command),
`.dropped` (what the gripper had caught is gone: it closed fully, on this motion or before it; `Homing`
has it too), `.at`, `.angles`, `.steps`, `.held_m` (the width between the pads while they hold
something, printed as `holding ~3.4 cm`, with the width at the close where it has shrunk since: the thing turns or
slides in the fingers; else None), `.marks` (where the points named on it are), `.lowest` (how
low the hand, and the measured Thing it holds, come there), `.tips` (as for a Grip). When a hand turns what it
holds over, the line below says which side of it, as it stood at the close, is at the bottom now and which on top. A pose out of reach, or without a way to it that is clear of
the table, raises `NotExecuted` (`Move left: NOT executed` with the reason and, for a pose out of reach,
any reachable ones near it: `reachable instead: ...`): nothing moved, and the rest of the cell does not
run (another `python` call in the same reply does). A motion that starts runs to its end, also when the
arm meets something. `BLOCKED` says that the grasp point ended more than 5 mm behind its command, as it
does when something holds the arm back. Neither that nor `.dropped` stops the cell, so test `.ok` in
code where the next motion depends on it. A Move does not say what a `grip=` on the way did:
`robot.state()` does.

A dry run's result can be the `dry_run=` of the next check, so that a grasp, the close and the carry
are checked as one path. Include each move's intended angles:
`d = robot.goto('left', p, **pick_angles, dry_run=True)`, `c = robot.gripper('left', 'close', dry_run=d)`,
then `m = robot.goto('left', place, **place_angles, dry_run=c)`. A reachable carry's
`m.down_at_grasp` is the world direction at the close that will point down at the destination
assuming a rigid grip (None without a carry); the lines below the result say the same in words. For two points A and B on the object at the close,
`np.dot(np.subtract(B, A), m.down_at_grasp)` is how far B will be BELOW A in metres (negative
means above). A real motion invalidates earlier dry runs.
Where a joint swing takes clearly fewer steps than the straight line, an empty hand's dry run says how many, and
how far its curve leaves the line; objects there are not looked at.

```
Grip right: closed on something ~3.4 cm wide (holding)  6 steps  [20 steps used]
```
`.holding` (True: the fingers stopped on something, or closed fully with something thin seen between
their tips; False: open, or closed fully; None: told to close, they stayed about fully open), `.width_m` (between the pads), `.opening`, `.tips` (closed fully: what
the wrist picture shows between the fingertips - 'something' thin, 'empty' or 'unclear'). A Move says `holding
something thin` for the first, and `.dropped` is set when that is gone later.

```
Thing#3 'red cup'  center (0.112, -0.083, 0.801)  top 0.836  size 0.071×0.069×0.071 round  grip_yaw any  on table  2 views (head, left_wrist) agree 97%
```
`.center` (x, y, z: the middle of the object), `.top`, `.size` (length, width, height), `.grip_yaw`
(the yaw that closes down-pointing fingers across its narrow side; None when round: any yaw), `.on` and
`.on_z` (what it stands on, and that surface's height), `.views`, `.agree` (two views or more: the share of
their outlines that this place and size explain), `.err_mm` (one view: how far off the guessed height may put it),
`.masks` (by camera), `.found`, `.warning`. A warning comes first when there is one (`⚠ 1 view (head): height guessed`). When
the object is not found it prints `NOT FOUND` with the reason and the candidates, and `.center` raises
NotFound.

```
Mask#7 head 'red cup' score 0.91  centroid (412, 233)  box (391, 210)-(433, 258)  1520 px
Spot (0.112, -0.083, 0.836) from head (412, 220) on the same surface in left_wrist  (~1.6 mm per pixel)
```
Mask: `.cam`, `.centroid` (x, y), `.score`, `.box` (x0, y0, x1, y1), `.area`, `.pixels` (bool array,
indexed [y, x]). Spot: `.xyz`, `.source`, `.warning`. A Spot or a Thing can stand for its point in `goto`.

Errors are Python exceptions with a message saying what to change: `ValueError` (bad or impossible
arguments; nothing happened), `NotExecuted` (a goto that cannot be done; nothing moved), `NotFound`,
`RobotError` (`NotExecuted` is one); the names are defined in the session. Catch them in code when
you have a plan B, or check a doubtful pose first with `dry_run=True`, which reports instead of
raising.
