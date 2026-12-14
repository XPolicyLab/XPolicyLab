"""Clean, self-contained ``robot`` proxy for RoboDojo XPolicyLab cells.

Units: metres and degrees. World frame: x to the robot's right, y away from the
robot, z up; nominal table height z = 0.765 m. Pixels are (x, y) = (col, row)
from the top-left corner.
"""

from __future__ import annotations

from riemann_rua.robot import results as R

from typing import Any, Callable


class RobotError(Exception):
    """A robot call could not be carried out; the message explains why."""


class NotExecuted(RobotError):
    """A requested motion could not be planned or executed; nothing moved."""


class Blocked(RobotError):
    """A motion stopped early due to physical obstruction or contact resistance."""


class Dropped(RobotError):
    """A held object was no longer held after a motion."""


class Robot:
    """Public RGB-only robot control and observation interface for RoboDojo."""

    def __init__(self, call: Callable[[str, tuple, dict], Any]):
        self._call = call

    # -- motion ----------------------------------------------------------------------------------
    def goto(
        self,
        arm,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        grip=None,
        path="auto",
        dry_run=False,
        contact=False,
        gentle=False,
    ):
        """Move an arm's grasp point to ``xyz`` (or relative ``by=(dx, dy, dz)``) with world angles.

        ``arm`` is 'left' or 'right'. ``pitch``/``yaw``/``roll`` are in degrees (omitted angles
        keep the arm's current target). ``grip`` sets an optional gripper opening ('open',
        'close', or 0..1) applied at motion start. ``path`` is 'auto', 'line', or 'swing'.
        ``dry_run=True`` checks IK reachability without moving the robot.
        """
        return self._call(
            "goto",
            (arm, xyz),
            dict(
                by=by,
                pitch=pitch,
                yaw=yaw,
                roll=roll,
                grip=grip,
                path=path,
                dry_run=dry_run,
                contact=contact,
                gentle=gentle,
            ),
        )

    def goto_points(
        self,
        arm,
        target_points,
        orientation_point,
        *,
        region="pad",
        grip=None,
        path="auto",
        dry_run=False,
        contact=False,
        gentle=False,
    ):
        """Compute and execute a 3-point gripper pose from target and orientation world points."""
        return self._call(
            "goto_points",
            (arm, target_points, orientation_point),
            dict(
                region=region,
                grip=grip,
                path=path,
                dry_run=dry_run,
                contact=contact,
                gentle=gentle,
            ),
        )

    def rotate_around_pivot(
        self,
        arm,
        *,
        axis_world,
        angle_deg,
        pivot_xyz,
        grip=None,
        path="auto",
        dry_run=False,
        contact=False,
        gentle=False,
    ):
        """Rotate an arm around ``pivot_xyz`` by ``angle_deg`` degrees about ``axis_world``."""
        return self._call(
            "rotate_around_pivot",
            (arm,),
            dict(
                axis_world=axis_world,
                angle_deg=angle_deg,
                pivot_xyz=pivot_xyz,
                grip=grip,
                path=path,
                dry_run=dry_run,
                contact=contact,
                gentle=gentle,
            ),
        )

    def park(self, arm="both"):
        """Move one arm ('left'/'right') or 'both' arms to their clear parking pose."""
        return self._call("park", (arm,), {})

    def gripper(self, arm, opening):
        """Set a gripper opening ('open', 'close', or a float in [0, 1])."""
        return self._call("gripper", (arm, opening), {})

    def open(self, arm, opening="open"):
        """Open a gripper (shorthand for ``gripper(arm, opening)``)."""
        return self.gripper(arm, opening)

    def close(self, arm):
        """Close a gripper (shorthand for ``gripper(arm, 'close')``)."""
        return self.gripper(arm, "close")

    def home(self, arm="both"):
        """Return one arm ('left'/'right') or 'both' arms to their initial poses."""
        return self._call("home", (arm,), {})

    def hold(self, n=1):
        """Hold current joint positions for ``n`` simulator steps."""
        return self._call("hold", (n,), {})

    def wait(self, n=1):
        """Hold current joint positions for ``n`` simulator steps."""
        return self._call("wait", (n,), {})

    # -- pure-RGB perception & geometry ----------------------------------------------------------
    def find(self, cam="head", text=None, *, at=None, points=None, labels=None, box=None):
        """Find matching 2D masks in an RGB camera image."""
        return self._call("find", (cam, text), dict(at=at, points=points, labels=labels, box=box))

    def measure(self, target, *, cams="auto"):
        """Estimate 3D position and bounds from calibrated pure-RGB views."""
        return self._call("measure", (target,), dict(cams=cams))

    def to_world(self, cam, xy, *, z=None, pair=None):
        """Project pixel ``xy`` onto a known plane ``z`` or triangulate a pixel ``pair``."""
        return self._call("to_world", (cam, xy), dict(z=z, pair=pair))

    def to_pixel(self, xyz, cam="head", *, frame_id=None):
        """Project a 3D world point into ``cam`` pixel coordinates ``(x, y)``."""
        return self._call("to_pixel", (xyz, cam), dict(frame_id=frame_id))

    def project_pixels(self, camera, pixels, *, z):
        """Project Nx2 pixels onto a known horizontal plane ``z`` using calibrated camera intrinsics."""
        import numpy as np
        from riemann_rua.robot.perception.cameras import Camera

        if isinstance(camera, str):
            cam_map = {"left": "left_wrist", "right": "right_wrist"}
            camera = self.camera(cam_map.get(camera, camera))
        px = np.asarray(pixels, dtype=float)
        if px.ndim == 1 and px.size == 2:
            px = px.reshape(1, 2)
        if px.ndim != 2 or px.shape[1] != 2 or not np.isfinite(px).all():
            raise ValueError("Expected Nx2 finite pixel pairs")
        if not np.isfinite(z):
            raise ValueError("Known plane height must be finite")
        px = px.copy()
        px[:, 0] = np.clip(px[:, 0], 0.0, camera.width - 1.0)
        px[:, 1] = np.clip(px[:, 1], 0.0, camera.height - 1.0)
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = camera.rotation, camera.position
        k = (
            camera.k
            if camera.k is not None
            else [
                [camera.focal_px, 0, camera.center_px[0]],
                [0, camera.fy_px or camera.focal_px, camera.center_px[1]],
                [0, 0, 1],
            ]
        )
        model = Camera(camera.name, camera.focal_px, pose, camera.width, camera.height, k=np.asarray(k))
        if len(px) <= 4096:
            return model.on_plane(px, float(z))
        return np.vstack([model.on_plane(px[i : i + 4096], float(z)) for i in range(0, len(px), 4096)])

    # -- reading ---------------------------------------------------------------------------------
    @property
    def task(self):
        """Official task description and initial arm poses."""
        return self._call("task", (), {})

    def state(self):
        """Current arm poses, gripper openings, holding flags, and execution step count."""
        return self._call("state", (), {})

    def image(self, cam="head"):
        """Current RGB image of ``cam`` as a uint8 numpy array (H, W, 3)."""
        return self._call("image", (cam,), {})

    def look(self, cams="head", *, grid=False, marks=None, masks=None, crop=None, zoom=None,
             tile=False, note=None):
        """Attach current RGB camera picture(s) to this cell's result.

        ``cams`` may be 'head', 'left_wrist', 'right_wrist', 'all', or a list.
        ``tile=True`` combines multiple camera views side-by-side into a single picture.
        """
        return self._call(
            "look",
            (cams,),
            dict(grid=grid, marks=marks, masks=masks, crop=crop, zoom=zoom, tile=tile, note=note),
        )

    def camera(self, cam="head"):
        """Calibrated camera intrinsics and current world pose."""
        return self._call("camera", (cam,), {})

    @property
    def step(self):
        return self.state().step

    @property
    def pose(self):
        st = self.state()
        return {"left": st.left, "right": st.right}

    @property
    def things(self):
        """Objects measured so far in this episode."""
        return self._call("things", (), {})

    def __repr__(self) -> str:
        return (
            "robot: goto, goto_points, rotate_around_pivot, park, gripper, home, hold, wait | "
            "find, measure, to_world, to_pixel, project_pixels | task, state, image, look, camera, things"
        )


__all__ = ["Blocked", "Dropped", "NotExecuted", "Robot", "RobotError"]


class _CleanStatus(R.Status):
    def __repr__(self) -> str:
        if self.step is None:
            head = ""
        elif self.step_limit is None:
            head = f"step {self.step}"
        else:
            head = f"step {self.step} of {self.step_limit} ({self.steps_left} left)"
        lines = ([head] if head else []) + [repr(a) for a in self.arms.values()]
        return "\n".join(lines)

    __str__ = __repr__


class _CleanTaskInfo(R.TaskInfo):
    def __repr__(self) -> str:
        lines = [f"Task: {self.instruction}"]
        if self.detailed_instruction and self.detailed_instruction.strip() != (self.instruction or "").strip():
            lines.append(f"Detail Description:\n{self.detailed_instruction.strip()}")
        if self.step is not None:
            lines.append(
                f"step {self.step}"
                if self.step_limit is None
                else f"step {self.step} of {self.step_limit} ({self.steps_left} left)"
            )
        for arm, (xyz, ang) in self.start.items():
            lines.append(
                f"  start {arm}: ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}) "
                f"pitch {ang[0]:.0f} yaw {ang[1]:.0f} roll {ang[2]:.0f}"
            )
        return "\n".join(lines)

    __str__ = __repr__
