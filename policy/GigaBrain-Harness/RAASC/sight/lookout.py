"""Where to look from: poses of the wrist cameras over an object, and which arm hides what.

Every pose of a grid (pitch, aside, arm) is tried, the pitches from the wrist camera's field of view (view_pitches), aside as far
as the whole top stays in the picture (view_asides); the one that leaves the most of the object shown in its worst picture wins,
the finer view on a tie, then the one least aside.  How far above: the nearest distance at which the object's whole top
fits in the wrist picture, but no nearer than the fingertips staying above the top.
"""

from __future__ import annotations

import math

import numpy as np

from ..arms.kinematics import arm_model
from ..arms.solver import find_joints
from ..arms.wrist import wrist_rotation
from ..core import spec
from ..core.frames import make_pose
from ..core.observation import ArmState
from ..core.scene_facts import GRASP_OFFSET, SIDES
from .cameras import PICTURE_H, PICTURE_W, WRIST_OFFSET, WRIST_PIXELS, PinholeCamera, wrist_camera_pose
from .picture import bounding_solid, region_of, share_shown, within
from .silhouette import robot_pixels

#: poses to either side, evenly up to the farthest the picture allows
ASIDE_STEPS = 2
NEAR_M = spec.CAMERA_NEAR_M  #: points nearer the camera than this are behind it


_OWN = {True: ("its own", "gripper"), False: ("the", "arm")}  #: (whose picture, which part) for a gripper in its own wrist picture, else


def covers_text(arm: str, cam: str, what: str):
    """'in the head picture the left arm is in front of <what>'; a gripper in its own wrist picture is named as such."""
    whose, part = _OWN[cam == f"{arm}_wrist"]
    return f"in {whose} {cam} picture the {arm} {part} is in front of {what}"

_LENS_FROM_GRASP, _LENS_BACK = WRIST_OFFSET[:3, 3] - np.array([GRASP_OFFSET, 0.0, 0.0]), WRIST_OFFSET[:3, 2]  #: in a hand pointing along x
def _camera_from_grasp(pitch: float):
    """For this pitch, with the hand pointing straight out from the robot: the camera's offset from the grasp point and its viewing axis, both in world axes."""
    hand = wrist_rotation(pitch, 0.0, 0.0)
    return hand @ _LENS_FROM_GRASP, -(hand @ _LENS_BACK)


def half_view_deg() -> float:
    """half the wrist camera's vertical field of view: atan((PICTURE_H / 2) / WRIST_FOCAL_PX) (31.2 deg)."""
    angle = math.atan(0.5 * PICTURE_H / WRIST_PIXELS)
    return math.degrees(angle)


def camera_dip_deg(pitch: float) -> float:
    """how far below level the wrist camera's axis looks for a hand at this pitch facing away (WRIST_OFFSET; past 90 it
    looks back towards the robot)."""
    _, axis = _camera_from_grasp(pitch)
    return math.degrees(math.atan2(-float(axis[2]), float(axis[1])))


def view_pitches() -> tuple[int, ...]:
    """The wrist pitches the lookout tries: from straight down (90) in steps of half the wrist camera's vertical field of
    view, as long as the whole picture still looks down (its upper edge below level, so the object on the table can be
    anywhere in it), each rounded to the whole degree the move command prints."""
    step, out, pitch = half_view_deg(), [], 90.0
    while camera_dip_deg(pitch) - step >= 0.0:
        out.append(int(round(pitch)))
        pitch -= step
    return tuple(out)


PITCHES = view_pitches()  #: the grid of wrist pitches tried (see view_pitches): 90, 59, 28


def _picture_planes() -> tuple[float, float]:
    """Half the angle the wrist picture covers (rad): across, and up and down; less the last pixel and the angle a settled
    arm stands off."""
    return tuple(math.atan((0.5 * side - 1.0) / WRIST_PIXELS) - spec.STANDS_RAD for side in (PICTURE_W, PICTURE_H))


def _top_radius(size, error: float) -> float:
    """Half the top's widest extent, with the object's own measurement error and how far off a settled arm stands."""
    return 0.5 * math.hypot(float(size[0]), float(size[1])) + error + spec.STANDS_M


def look_distance(size, pitch: float, error: float = 0.0, top_error: float | None = None) -> float:
    """Camera to the top's middle along its view (m): a ball around the whole top clears the picture's edges, and the
    fingertips stay above the top by its error (``top_error``, else ``error``) and the most the arm is off its command."""
    fits = _top_radius(size, error) / math.sin(min(_picture_planes()))
    camera, axis = _camera_from_grasp(pitch)
    pointing = wrist_rotation(pitch, 0.0, 0.0)[:, 0]
    # the tips at grasp + TIPS_BEYOND along the pointing axis, the grasp at top - d axis - camera: tips z >= top + margin
    margin = (error if top_error is None else top_error) + spec.FREE_LAG_MOST_M
    clear = (float(camera[2]) - spec.TIPS_BEYOND * float(pointing[2]) + margin) / max(-float(axis[2]), 1e-9)
    return max(fits, clear)


def view_asides(size, distance: float, error: float = 0.0) -> np.ndarray:
    """How far aside (m, ASIDE_STEPS either way and straight over) that ball stays inside the picture's left and right edges."""
    half = _picture_planes()[0]
    most = (distance * math.sin(half) - _top_radius(size, error)) / math.cos(half)
    return max(0.0, most) * np.arange(-ASIDE_STEPS, ASIDE_STEPS + 1) / ASIDE_STEPS


class LookPose:
    def __init__(self, arm: str, point: np.ndarray, pitch: int, shown: dict[str, float], distance: float):
        self.arm, self.point, self.pitch, self.shown, self.distance = arm, point, pitch, shown, distance

    @property
    def worst(self) -> float:
        return min(self.shown.values())


class Lookout:
    """Where-to-look and who-is-in-the-way answers, from the pictures a Perception currently holds."""

    def __init__(self, eye):
        self.eye = eye

    # -- hovering ----------------------------------------------------------------------------------
    def advice(self, fit, held_by: str | None) -> str:
        busy = {arm for arm in SIDES if self.eye.holding(arm)} | ({held_by} if held_by else set())
        pose = self.best_pose(fit, busy)
        return _look_from(pose) if pose is not None else self._no_look(fit, busy)

    def _no_look(self, fit, busy: set[str]) -> str:
        """Why no wrist camera can look down: none reaches a pose at all, or only one whose gripper holds something."""
        blocked = self.best_pose(fit, set()) if busy else None
        arm = blocked.arm if blocked is not None and blocked.arm in busy else None
        if arm is None:
            return "no close top-down view is possible with either wrist camera, so its size stays rough"
        return (f"a top-down look would need the {arm} wrist camera, whose gripper holds an object that blocks the view: "
                "accept a rough size, or set that object down first")

    def best_pose(self, fit, busy: set[str]) -> LookPose | None:
        """The pose that shows the most of the object in its worst picture (R; on a tie the nearer view, then the one least aside), or None when no arm
        reaches any."""
        frame = self.eye.frame
        if frame is None or not fit.ok or fit.size is None or fit.top is None:
            return None
        head = self.eye.pictures().get("head")
        bottom = fit.top - fit.size[2] if fit.bottom is None else fit.bottom
        solid = bounding_solid(fit.center, fit.size, fit.yaw, fit.round, bottom, fit.top)
        target = np.array([fit.center[0], fit.center[1], fit.top])
        sides = SIDES if fit.center[0] < 0 else SIDES[::-1]  # the near arm first
        arms = [a for a in sides if a not in busy] or [sides[0]]
        best = None
        # the picture keeps what reaches past the footprint and the place's error (the sum, as list_grasps' opening); the fingertips
        # stay over the top by the place's and the top's error added (as hand_math.top_error_m)
        error, shape = (fit.err_mm or 0.0) / 1000.0, (getattr(fit, "shape_mm", 0.0) or 0.0) / 1000.0
        place = math.sqrt(max(error * error - shape * shape, 0.0))
        places = self._candidates(target, arms, fit.size, place + shape, place + (fit.top_err_mm or 0.0) / 1000.0)
        for arm, point, pitch, distance, aside in sorted(places, key=lambda p: (p[3], abs(p[4]))):  # the ties' order
            shown = self._shown_from(frame, head, arm, point, pitch, solid)
            if shown is not None and (best is None or min(shown.values()) > best.worst):
                best = LookPose(arm, point, pitch, shown, distance)
                if best.worst >= 1.0:  # no other shows more
                    break
        return best

    @staticmethod
    def _candidates(target, arms, size, error, top_error=None):
        """(arm, grasp point, pitch, camera distance, aside) of every pose of the grid."""
        for pitch in PITCHES:
            camera, axis = _camera_from_grasp(pitch)
            distance = look_distance(size, pitch, error, top_error)
            over = target - distance * axis - camera
            for aside in view_asides(size, distance, error):
                for arm in arms:
                    yield arm, over + np.array([aside, 0.0, 0.0]), pitch, distance, float(aside)

    @staticmethod
    def _shown_from(frame, head, arm, point, pitch, solid) -> dict[str, float] | None:
        """Per camera, the fraction of the object visible with the arm at that pose; None if the solver finds no usable joints."""
        model = arm_model(arm)
        answer, _ = find_joints(model, make_pose(wrist_rotation(pitch, 0.0, 0.0), point), frame.arms[arm].joints)
        if not answer.usable:
            return None
        wrist = model.wrist(answer.q)
        arms = {**frame.arms, arm: ArmState(answer.q, wrist, frame.arms[arm].gripper)}
        cameras = [PinholeCamera(f"{arm}_wrist", WRIST_PIXELS, wrist_camera_pose(wrist))]
        cameras += [] if head is None else [head.camera]
        openings = None if head is None else head.openings
        return {c.name: share_shown(c, solid, robot_pixels(c, arms, openings)) for c in cameras}

    # -- hiding ------------------------------------------------------------------------------------
    def arm_hiding(self, picture, points: np.ndarray) -> str | None:
        """R  Of the arms, the one whose pixels cover the biggest share of these points in this picture, or None if no arm
        covers any of them."""
        pixels, depth = picture.camera.project(points)
        shown = within(picture.camera, pixels, 0) & (depth > NEAR_M)
        if not shown.any():
            return None
        at = np.round(pixels[shown]).astype(int)
        shares = {arm: float(_hiding(picture, arm)[at[:, 1], at[:, 0]].mean()) for arm in self.eye.rig.arms if arm in picture.arms}
        worst = max(shares, key=shares.get, default=None)
        return None if worst is None or not shares[worst] > 0.0 else worst

    def hiding_from_head(self, center, size) -> str | None:
        """arm_hiding for the head picture, sampled at nine points of the footprint at the centre's height."""
        head = self.eye.pictures().get("head")
        if head is None:
            return None
        half = 0.5 * np.asarray(size[:2], float)
        offsets = [(dx, dy) for dx in (-half[0], 0.0, half[0]) for dy in (-half[1], 0.0, half[1])]
        return self.arm_hiding(head, np.array([np.asarray(center, float) + [dx, dy, 0.0] for dx, dy in offsets]))

    @staticmethod
    def arm_over(pictures, points: np.ndarray) -> str | None:
        """M  The share of a place each arm covers, in every picture that shows most of the place (MAJORITY of its points
        inside the picture) and where the robot covers any of it ('in the head picture the left arm is in front of 37% of that
        place'); None if no arm covers any of it.  No gate on the covered share (C.4)."""
        place = [covers_text(arm, cam, f"{percent:.0f}% of that place") for arm, cam, percent in Lookout.covering(pictures, points)]
        return "; ".join(place) if place else None

    @staticmethod
    def covering(pictures, points: np.ndarray) -> list[tuple[str, str, float]]:
        """(arm, camera, percent of the place it covers) behind arm_over's text, in the same order."""
        found = []
        for picture in pictures:
            region, share = region_of(picture.camera, points)
            if region is None or share <= spec.MAJORITY or not region.any():
                continue
            labels = picture.parts()[region]
            arms: dict[str, int] = {}
            for value, count in zip(*np.unique(labels[labels > 0], return_counts=True)):
                arm = picture.arm_of(int(value))
                arms[arm] = arms.get(arm, 0) + int(count)
            for arm, count in sorted(arms.items(), key=lambda item: -item[1]):
                found.append((arm, picture.cam, 100 * count / labels.size))
        return found

    @staticmethod
    def covered_pixel(picture, xy) -> str | None:
        """Advice for a clicked pixel that lies on the robot, or None if the robot is not there.  The pixel itself is looked up in
        the robot's part labels widened by GROWTH_PX (N, core/spec.py: rasterisation), no patch and no majority."""
        labels = picture.parts(growth=spec.GROWTH_PX)
        row, column = picture.nearest(xy)
        value = int(labels[row, column])
        if value == 0:
            return None
        arm = picture.arm_of(value)
        text = covers_text(arm, picture.cam, f"({xy[0]:.0f}, {xy[1]:.0f})")
        elsewhere = "a different camera's picture is needed for the measurement"
        return f"{text}: {elsewhere}" if picture.cam == f"{arm}_wrist" else f"{text}: {clear_view([(arm, picture.cam)])}, or {elsewhere}"


def _look_from(pose: LookPose) -> str:
    """The advice to look down from ``pose``, with what the robot would still hide there."""
    place = ", ".join(f"{v:.3f}" for v in pose.point)
    still = [f"roughly {100 * (1.0 - share):.0f}% of it in {cam}" for cam, share in pose.shown.items() if share < 1.0]
    return (f"a wrist camera above it, via robot.move('{pose.arm}', ({place}), pitch={pose.pitch}, yaw=0), adds a second side; "
            "measure the object again afterwards" + (f" (even there the robot covers {', '.join(still)})" if still else ""))


def _hiding(picture, arm: str) -> np.ndarray:
    """The arm's pixels in the picture, with what its gripper holds when this is its own wrist picture."""
    covered = picture.arm_pixels(arm)
    held = picture.held
    return covered | held if held is not None and picture.cam == f"{arm}_wrist" else covered


def clear_view(pairs) -> str:
    """'take the left arm out of the head camera's view before measuring again' for (arm, camera) pairs; a gripper in its own
    wrist camera cannot leave that view, so for those another camera's picture is the advice."""
    movable = [(arm, cam) for arm, cam in pairs if cam != f"{arm}_wrist"]
    if not movable:
        return "a different camera's picture is needed for the measurement"
    arms = list(dict.fromkeys(arm for arm, _ in movable))
    cams = list(dict.fromkeys(cam for _, cam in movable))
    which = f"the {' and '.join(arms)} arm{'s' if len(arms) > 1 else ''}"
    view = f"the {cams[0]} camera's view" if len(cams) == 1 else f"the {' and '.join(cams)} cameras' views"
    return f"take {which} out of {view} before measuring again"
