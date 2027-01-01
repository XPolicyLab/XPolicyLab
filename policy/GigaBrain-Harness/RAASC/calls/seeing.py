"""Pictures, outlines, points, and what is read from them."""

from __future__ import annotations

import numpy as np

from . import natives
from .hand_math import on_plane
from ..core import spec


class Seeing:
    """outline, locate, pixel_to_point, point_to_pixel, frame, view, camera_info"""

    @natives.sends(natives.OUTLINE)
    def outline(self, cam, query=None, *, box=None):
        """SAM3 outlines in the picture camera ``cam`` shows right now, as a list of Outline, best first.

        query: words ('blue bowl': each instance over the presence score), one pixel (x, y): what covers it, or clicks
        [(x, y, 1), (x, y, 0), ...]: 1 on the object, 0 off it. box=(x0, y0, x1, y1), the right and bottom edges excluded,
        alone or with a pixel or clicks, not with words.
        """
        return locals()

    @natives.sends(natives.LOCATE)
    def locate(self, target, *, cams="all"):
        """Combines every camera that shows one object into a single 3-D measurement of it, a Located.

        Targets: words such as 'blue bowl'; one Outline; (cam, (x, y)); several Outlines of this object, each from its own
        camera; or a Located from before, measured anew at its present place. cams='all' uses each camera in which it shows;
        a list keeps to those cameras, though an Outline or (cam, (x, y)) target adds its own. On the result, .center and .top
        give its position, .size its extent, .grip_yaw the yaw to grasp it at, .on_z the height of what it rests on, and
        .views the views it was measured in.
        """
        return locals()

    @natives.sends(natives.PIXEL_TO_POINT)
    def pixel_to_point(self, cam, pixel, *, on="surface"):
        """The world point that pixel ``pixel`` of camera ``cam`` shows, as a PointFix (.xyz, .source, .warning).

        on='surface': the surface there - the table top where the pixel shows bare table, else texture matched between two
        cameras, else a measured object outlined at that pixel, else the table top. on=0.80, a height in metres: the point at that height on the pixel's line
        of sight. on=(cam2, (x2, y2)), the same point in a second camera: both lines of sight intersected.
        """
        return locals()

    @natives.sends(natives.POINT_TO_PIXEL)
    def point_to_pixel(self, cam, xyz):
        """Where world point ``xyz`` - or each point of a list of them - falls in ``cam``'s picture, as a Projection (a list
        of them for a list): .xy, None outside the picture or behind the camera; .inside; .depth_m in front of the camera;
        .hidden_by, 'left' or 'right' when that arm's surface lies between the camera and the point at its pixel or one
        pixel from it. Fingers are drawn at their reported opening, so for a gripper seen by its own wrist camera None does
        not guarantee that the point shows. The robot is drawn once per call (about 10-130 ms): pass many points together."""
        return locals()

    @natives.sends(natives.FRAME)
    def frame(self, cam="head"):
        """The RGB picture of one camera as it is now: a Picture, a uint8 numpy array of shape (H, W, 3) that also keeps
        .cam, .step and .camera (the CameraReport at the moment it was taken). Arrays computed from it keep none of these."""
        return locals()

    @natives.sends(natives.VIEW)
    def view(self, cams="head", *, world=None, outlines=None, marks=None, grid=False, crop=None, zoom=None, tile=False, note=None):
        """Shows you the pictures the cameras take now: they come with this cell's result.

        cams: 'head', 'left_wrist', 'right_wrist', a list of them, or 'all'. grid=True writes pixel coordinates over it.
        marks=[(x, y), (x, y, 'label')] draws pixels; world= draws points of the world, one or a list of (x, y, z),
        ((x, y, z), 'label'), a Located, a PointFix, or an (N, 3) array; outlines=[...] draws Outlines and Located.
        crop=(x0, y0, x1, y1), with a factor zoom= such as 3, enlarges one region, its labels still in full-picture pixels.
        tile=True joins several cameras into one image that counts once. note adds words to each caption.
        """
        return locals()

    @natives.sends(natives.CAMERA_INFO)
    def camera_info(self, cam="head"):
        """One camera now, as a CameraReport: .K (3x3 intrinsics), .position, .R (its columns are the camera's axes in the
        world: x to the right in the picture, y up in the picture, z out of the back of the lens; it looks along -z,
        .forward), .project(xyz) -> (x, y) or None without drawing the arms, and .ray((x, y)) -> start and unit direction
        of that pixel's line of sight."""
        return locals()

    def _compare_rays(self, cam, info) -> list[str]:
        """Once per camera: our pixel ray against pixel_to_point's."""
        if cam in self._rays_compared:
            return []
        self._rays_compared.add(cam)
        column, row = float(info.width) * 0.5 + spec.RAY_CHECK_PX[0], float(info.height) * 0.5 + spec.RAY_CHECK_PX[1]
        try:
            fix = self.pixel_to_point(cam, (column, row), on=spec.RAY_CHECK_Z)
        except Exception as exc:  # noqa: BLE001  (a check only)
            return [f"ray check skipped ({exc})"]
        if fix.xyz is None:
            return []
        xs, ys, _ = on_plane(info, spec.RAY_CHECK_Z)
        ours = np.array([g[int(row), int(column)] for g in (xs, ys)])
        error = float(np.linalg.norm(ours - np.asarray(fix.xyz[:2])))
        return [f"WARNING: pixel rays of {cam} differ from robot.pixel_to_point by {1000 * error:.1f} mm"] if error > spec.RAY_CHECK_M else []
