"""The ``robot`` object a cell sees.  Every call travels to the host process, which owns the arms,
the cameras and the perception models; results come back as the plain types of
:mod:`hexashell.robot.results`.

Units: metres, degrees.  World frame: x to the robot's right, y away from the robot, z up; the
table top is at z = 0.765.  Pixels are (x, y) = (column, row) from the top-left corner.
"""

from __future__ import annotations

from typing import Any, Callable


class RobotError(Exception):
    """A robot call could not be carried out; the message says why."""


class NotExecuted(RobotError):
    """A goto that cannot be done as asked (out of reach, too low, no way clear of the table): nothing
    moved.  The message gives the reason and, for a pose out of reach, any reachable ones found near it."""


class Robot:
    def __init__(self, call: Callable[[str, tuple, dict], Any]):
        self._call = call

    # -- motion (uses steps) ---------------------------------------------------------------------
    def goto(self, arm, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None,
             path="auto", dry_run=False):
        """Move an arm's grasp point (between the finger pads) to ``xyz`` with the given angles.

        arm: 'left' or 'right'.  xyz: world point; ``by=(dx, dy, dz)`` moves relative to it (or to
        the current point when xyz is None).  pitch/yaw/roll (degrees) left out stay as this arm's
        last motion asked for them: pitch 90 points the fingers straight down; yaw turns them about the
        vertical (at pitch 90, yaw 0 closes the fingers along world x, yaw 90 along y); roll turns them
        about the pointing direction (pointing level, +roll tips the top of an upright held object to
        the hand's right).  grip: an opening ('open', 'close' or 0..1) the gripper starts moving to as
        the motion starts.  path: 'line' (the grasp point goes straight), 'swing' (the joints turn
        straight to the pose, the grasp point on a curve) or 'auto' (the line; where there is none,
        the swing, and a note says so).

        Returns a Move (.ok, .reached, .blocked, .lag_mm, .dropped, .at, .angles, .lowest, .steps).  A
        pose out of reach, or without a way to it that is clear of the table, raises NotExecuted, and
        nothing moves.  Objects and the other arm are not checked.  A motion that starts runs to its
        end, also when the arm meets something on the way, and raises nothing: read .ok.

        dry_run=True only checks (no motion, no steps) and reports an unreachable pose instead of
        raising.  dry_run may also be the result of an earlier dry run (this or gripper's): the check
        then starts where that one leaves the robot, as though it had run - after a planned close, with
        what the close is supposed to catch in the hand.
        """
        return self._call("goto", (arm, xyz), dict(by=by, pitch=pitch, yaw=yaw, roll=roll, grip=grip,
                                                    path=path, dry_run=dry_run))

    def both(self, left, right):
        """Move both arms in the same steps: it takes the steps of the longer motion, not their sum.

        left, right: a dict of goto's arguments for that arm, e.g. dict(xyz=(x, y, z), pitch=90, grip='open') or
        dict(by=(0, 0, 0.1)); dict(grip='close') for its gripper alone; or 'home'.  Both start at once; each ends as goto,
        gripper or home would.  Returns a Both (.left, .right: a Move, Grip or Homing; .ok; .steps).  When either cannot be done, or
        the arms would come too close to each other on the way, it raises NotExecuted and neither moves."""
        return self._call("both", (left, right), {})

    def gripper(self, arm, opening, dry_run=False):
        """Open or close a gripper: 'open', 'close' or 0..1 (1 = fully open, ~8.9 cm gap).
        Returns a Grip (.ok: done as told; .opening, .width_m, .holding: True when the fingers stopped on something,
        False when open or closed fully, None when told to close they stayed about fully open; .tips:
        closed fully, what the wrist picture shows between the fingertips).  Closing keeps squeezing
        until changed.  dry_run=True, or an earlier dry run to go on from, only plans it (nothing moves,
        no steps): a planned close is supposed to catch what is between the fingers, and the dry runs
        that go on from it carry it."""
        return self._call("gripper", (arm, opening), {"dry_run": dry_run} if dry_run else {})

    def home(self, arm="both"):
        """Return an arm, or both at once, to the starting pose: a straight lift of up to 6 cm when low,
        then a swing of the joints.  Never refused; a note says when the way was not clear of the table.
        Returns a Homing."""
        return self._call("home", (arm,), {})

    def wait(self, n):
        """Hold everything still for n steps (one step = 0.04 s of simulated time), n <= 200, for things that move by
        themselves: the other motions return once the arm stands still.  Returns a Waited (.moved_m)."""
        return self._call("wait", (n,), {})

    def mark(self, arm, **points):
        """Name points on what ``arm`` holds, or on what it is about to close on, in world coordinates as they are now:
        robot.mark('right', tip=(x, y, z), handle=(x, y, z)); up to 6; without points, none are kept.  From then on they go
        with that hand, supposing that the thing does not slip in it: each of its Moves, dry runs that carry it included,
        prints where they are, and .marks has them ({'tip': (x, y, z), ...}).  The other hand takes them over when it closes
        on the same thing.  Nothing moves, no steps."""
        return self._call("mark", (arm, points), {})

    def reach(self, arm, xyz, pitch=None, yaw=None, roll=None):
        """Which angles ``arm`` reaches the point ``xyz`` with: for each pitch from 90 (straight down) to 0
        (level), the yaws, tried every 15 degrees, at roll 0 (or ``roll``); ``pitch`` or ``yaw`` given: only
        that one.  With both given: the heights it reaches with them over that x, y, to the mm.  The end pose
        only: the way there is not checked (goto(..., dry_run=True) does).  Nothing moves, no steps.  Returns
        a Reach (.ok: it reaches xyz itself; .reaches: every (pitch, yaw, roll) that does; .steepest;
        .heights: (lowest, highest) of each range)."""
        return self._call("reach", (arm, xyz), dict(pitch=pitch, yaw=yaw, roll=roll))

    # -- perception (free: no steps) -------------------------------------------------------------
    def find(self, cam="head", text=None, *, at=None, points=None, labels=None, box=None):
        """Outline objects in one camera's current picture with SAM3.

        text: a short noun phrase ('red cup'); returns what fits it, best first, at most 8.
        at=(x, y): the object under that pixel.  points=[(x, y), ...] with labels=[1, 0, ...]
        (1 = on the object, 0 = not on it).  box=(x0, y0, x1, y1).  Returns a list of Mask.
        """
        return self._call("find", (cam, text), dict(at=at, points=points, labels=labels, box=box))

    def measure(self, target, *, cams="auto"):
        """Measure an object in 3-D from the cameras that see it.

        target: text ('red cup'), a Mask, (cam, (x, y)), a list of Masks of the same object in
        different cameras, or a Thing measured before (looked for where it was last seen, or where a
        hand set it down).
        cams: 'auto' (all cameras that see it) or a list of camera names.  Returns a Thing
        (.center, .top, .size, .grip_yaw, .on_z, .views).
        """
        return self._call("measure", (target,), dict(cams=cams))

    def to_world(self, cam, xy, *, z=None, pair=None):
        """The world point seen at pixel ``xy`` of camera ``cam``.

        Default: the surface under the pixel - the table top where the picture shows bare table, else
        matched between two cameras' pictures where it has texture, else on the measured object outlined
        there, else the table top with a warning; the Spot says which.
        z=0.80: where the pixel's ray meets the plane z = 0.80.
        pair=(cam2, (x2, y2)): triangulate with the same point seen in a second camera.
        Returns a Spot (.xyz, .source, .warning).
        """
        return self._call("to_world", (cam, xy), dict(z=z, pair=pair))

    def to_pixel(self, xyz, cam="head"):
        """Pixel (x, y) where world point ``xyz`` appears in ``cam``, or None if out of view."""
        return self._call("to_pixel", (xyz, cam), {})

    # -- reading ---------------------------------------------------------------------------------
    @property
    def task(self):
        """The task: instruction, steps used, start pose of each arm, and the end state in your skill."""
        return self._call("task", (), {})

    def state(self):
        """Both arms now: grasp point, angles, gripper opening and holding, distance from home;
        the steps used."""
        return self._call("state", (), {})

    def image(self, cam="head"):
        """The current RGB picture of a camera as a numpy array (H, W, 3), uint8."""
        return self._call("image", (cam,), {})

    def look(self, cams="head", *, grid=False, marks=None, masks=None, crop=None, zoom=None,
             tile=False, note=None):
        """Attach the current picture(s) to this cell's result, so you can see them.

        cams: a camera name or a list ('head', 'left_wrist', 'right_wrist'); 'all' = the three.
        grid=True: coordinate grid with pixel labels.  marks: points to draw, each (x, y) or
        (x, y, 'label'), or world points as ('world', (x, y, z), 'label').  masks: Masks or Things
        to outline.  crop=(x0, y0, x1, y1) and zoom (e.g. 3): enlarge a region; the labels of a grid stay
        the full picture's pixel coordinates.  tile=True: the cameras side by side in one image.
        note: a caption of your own.  Pictures are taken at the moment of the call.
        """
        return self._call("look", (cams,), dict(grid=grid, marks=marks, masks=masks, crop=crop, zoom=zoom,
                                                tile=tile, note=note))

    def camera(self, cam="head"):
        """Camera model: focal length (px), image centre, pose in the world now."""
        return self._call("camera", (cam,), {})

    @property
    def things(self):
        """Every object measured so far in this episode (latest measurement of each)."""
        return self._call("things", (), {})

    def __repr__(self) -> str:
        return ("robot: goto, both, gripper, home, wait, mark, reach | find, measure, to_world, to_pixel | "
                "task, state, image, look, camera, things")
