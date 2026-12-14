# 3. The `robot` API

Cameras are named 'head', 'left_wrist' and 'right_wrist' ('left' and 'right' work too). Arms are
'left' and 'right'.

Motion - uses steps; each call returns when the motion is done:

| call | what it does | returns |
|---|---|---|
| `robot.goto(arm, xyz, pitch=, yaw=, roll=, grip=, path='auto')` | moves the grasp point to `xyz` with those angles (`path`: 'auto' attempts a straight Cartesian line then falls back to joint interpolation; 'line' requires a straight Cartesian line; 'swing' uses joint interpolation); `grip` ('open', 'close' or 0..1) starts as the move starts | Move |
| `robot.goto(arm, by=(dx, dy, dz))` | moves relative to where it is (with `xyz` too: relative to `xyz`) | Move |
| `robot.goto(..., dry_run=True)` | only checks kinematic reachability, path, and step count; nothing moves | Move |
| `robot.goto(..., contact=True)` | marks a contact-expected move (press, push, or insertion) | Move |
| `robot.gripper(arm, opening)` | 'open', 'close' or 0..1 (mechanical span up to 0.089 m between pads) | Grip |
| `robot.home(arm='both')` | moves back to the start pose; grippers unchanged | Homing |
| `robot.wait(n)` | holds everything still for n steps (n <= 200) | Waited |

Seeing and measuring - no steps used:

| call | what it does | returns |
|---|---|---|
| `robot.look(cams='head', grid=, marks=, masks=, crop=, zoom=, tile=)` | attaches the current picture(s) to this call's result (see section 4) | Picture |
| `robot.find(cam, 'red cup')` | outlines matching region candidates in the image, best first | list of Mask |
| `robot.find(cam, at=(x, y))` | outlines the region under that pixel | list of Mask |
| `robot.find(cam, points=[(x, y), ...], labels=[1, 0, ...])`, `box=(x0, y0, x1, y1)` | outline from foreground/background points or a bounding box | list of Mask |
| `robot.measure(target)` | 3-D position, top, size and grasp angle from calibrated views; `target` is words, a Mask, `(cam, (x, y))`, or a Thing | Thing |
| `robot.to_world(cam, (x, y))` | the world point seen at a pixel; `z=` or `pair=(cam2, (x2, y2))` (section 4) | Spot |
| `robot.to_pixel(xyz, cam)` | where a world point appears in a camera's picture, or None | (x, y) |

Reading - no steps used:

| call | what it gives |
|---|---|
| `robot.task` | official instruction and start poses |
| `robot.state()` | both arms: grasp point, angles, gripper, holding, distance from the start pose; elapsed step count. One arm: `robot.state().left` - `.at`, `.angles`, `.gripper`, `.holding` |
| `robot.image(cam)` | the current picture as an RGB numpy array (480, 640, 3) |
| `robot.camera(cam)` | a camera's focal length, centre and pose now |
| `robot.things` | objects measured so far in this episode |

Results print factual outcomes, and their fields can be used directly in code:

```
Move left: at (0.112, -0.083, 0.861) pitch 90 yaw 12 roll 0  ±1 mm 0°  14 steps (line)
```
`.ok` (reached and not blocked), `.reached`, `.blocked`, `.lag_mm` (distance between actual and
commanded grasp point), `.dropped`, `.at`, `.angles`, `.steps`. An unreachable pose raises
`NotExecuted` (nothing moves) and lists reachable alternatives when available. Inspect `.ok`,
`.reached`, `.blocked`, and `.at` after moves that approach objects or surfaces.

```
Grip right: closed on something ~3.4 cm wide (holding)  6 steps
```
`.holding` (True when the fingers stopped on an object; False when open or closed fully; None when
blocked near fully open), `.width_m`, `.opening`. Always inspect `.holding` and `.width_m` after
closing before lifting.

```
Thing#3 'red cup'  center (0.112, -0.083, 0.801)  top 0.836  size 0.071×0.069×0.071 round  grip_yaw any  on table  2 views (head, left_wrist) ±3mm
```
`.center` (x, y, z), `.top`, `.size` (length, width, height), `.grip_yaw`, `.on`, `.on_z`,
`.views`, `.err_mm`, `.masks`. When not found, it prints `NOT FOUND` and `.center` raises
`NotFound`.

```
Mask#7 head 'red cup' score 0.91  centroid (412, 233)  box (391, 210)-(433, 258)  1520 px
Spot (0.112, -0.083, 0.836) from head (412, 220) on plane z=0.836  (~1.6 mm per pixel)
```

Errors are Python exceptions: `ValueError` (invalid arguments), `NotExecuted` (unreachable pose;
nothing moved), `NotFound`, `RobotError`. Catch them in code when you have a fallback plan, or
check doubtful poses first with `dry_run=True`.
