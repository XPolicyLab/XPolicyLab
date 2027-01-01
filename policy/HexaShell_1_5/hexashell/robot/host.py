"""The host side of ``robot.*``: owns the motion driver, the cameras and the perception tools.

``dispatch`` is what the kernel calls for every robot call a cell makes.  Arguments come from the
sandbox: they are checked here, and errors the model should see come back as
:class:`~hexashell.kernel.host.CallFailed`.  When the episode ends during a call, the call answers
:class:`~hexashell.kernel.host.Stop` and so does every later one.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from ..errors import Refused
from ..kernel.host import CallFailed, Stop
from ..motion.driver import Driver, EpisodeOver, MotionError, Solid, display_angles
from ..motion.chain import slide
from ..motion.rig import ROBODOJO, Rig
from ..state import CAMERAS, Snapshot, parse_obs
from ..xpl.bridge import Bridge
from . import results as R
from ..vision import overlay
from ..vision.cameras import cameras_for, check_cam
from ..vision.fingertips import Watch, read as read_tips

PUBLIC = ("goto", "both", "gripper", "home", "wait", "mark", "reach", "find", "measure", "to_world", "to_pixel", "task",
          "state", "image", "look", "camera", "things")
#: The calls that may close a hand on something or let go of it (see RobotHost._carry).
MOTIONS = ("goto", "both", "gripper", "home", "wait")
#: What each arm of robot.both may be given: goto's arguments.
BOTH_ARGS = ("xyz", "by", "pitch", "yaw", "roll", "grip", "path")
#: The gap between the pads has changed since the close when it has shrunk by this share of it and by this much (m).
SHRUNK, SHRUNK_M = 0.08, 0.003
#: The height of a Thing measured from one picture is a guess when its centre may be off by more than this (mm).
ROUGH_MM = 10.0
#: Points robot.mark keeps per hand at most.
MARKS_MAX = 6


def describe_verdict(verdict: dict | None) -> str:
    v = verdict or {}
    if v.get("abandoned"):
        return "the evaluation stopped this episode"
    return "the episode is over"


class RobotHost:
    def __init__(self, bridge: Bridge | None, first: Snapshot, *, scene=None,
                 log: Callable[[dict], None] | None = None,
                 attach: Callable[[str, np.ndarray, str], None] | None = None,
                 on_step: Callable[[int, dict, dict], None] | None = None, rig: Rig = ROBODOJO,
                 held_width: bool = False, fingertips: bool = False):
        self.bridge = bridge
        #: the width a hand holds in Move and state() results (Move.held_m, ArmStatus.width_m)
        self.held_width = held_width
        #: look in the wrist picture whether a gripper that reads closed fully holds something thin (Move.tips,
        #: Grip.tips); off by default
        self.fingertips = fingertips
        self.tips = {arm: Watch() for arm in rig.arms}
        self.snap = first
        #: per camera, the snapshot of the latest picture the model has seen (the start pictures, then
        #: robot.look's from earlier turns): to_world checks picked pixels against it
        self.shown: dict[str, Snapshot] = dict.fromkeys(first.images, first)
        self.looked: dict[str, Snapshot] = {}
        self.log = log or (lambda event: None)
        self.attach = attach or (lambda kind, image, caption: None)
        self.on_step = on_step or (lambda seq, obs, action: None)
        self.rig = rig
        self.driver = Driver(self, first, log=self.log, rig=rig)
        self.scene = scene
        self.verdict: dict | None = None
        #: the end state in the skill the model wrote from the demonstration, for robot.task (runtime/demo.py)
        self.end_state = ""
        #: the perception told when a hand closes on something and lets go (see _carry), if any
        self.carry = None
        if scene is not None:
            self.bind_scene(scene)

    def bind_scene(self, scene) -> None:
        """Give the perception its pictures (RoboDojo's Scene reads them from this host), and tell it what
        the hands carry."""
        scene.bind(self)
        self.carry = scene

    # -- what a benchmark other than RoboDojo answers differently --------------------------------
    def over(self) -> bool:
        """Whether the episode has ended."""
        return self.verdict is not None or self.bridge.over

    def over_reason(self) -> str:
        if self.verdict is None:
            self.verdict = self.bridge.verdict or {}
        return describe_verdict(self.verdict)

    def pictures_now(self, cams=None) -> dict[str, np.ndarray]:
        """The cameras' latest pictures (``cams``: those needed, when not all)."""
        return self.snap.images

    def cameras_now(self, cams=None) -> dict:
        """The camera models of those pictures."""
        return cameras_for(self.snap)

    # -- the driver's link to the simulator ------------------------------------------------------
    def act(self, action: dict) -> Snapshot:
        seq, obs = self.bridge.act(action)
        self.snap = parse_obs(obs, seq, step=self.bridge.actions_out)
        self.on_step(seq, obs, action)
        return self.snap

    # -- dispatch ----------------------------------------------------------------------------------
    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        if self.over():
            raise Stop(self.over_reason())
        if name not in PUBLIC:
            raise CallFailed("RobotError", f"robot has no '{name}'")
        method = getattr(self, "_" + name)
        start_step, start_actions = self.snap.step, self.driver.actions
        hands = self._hands() if self.carry is not None and name in MOTIONS else None
        try:
            return method(*args, **kwargs)
        except EpisodeOver as exc:
            # name the call it ended in
            self.verdict = exc.verdict or {}
            end = self.bridge.actions_out if self.bridge is not None else None  # the actions sent
            into = (end - start_step if end is not None and start_step is not None
                    else self.driver.actions - start_actions)
            self.log({"kind": "verdict", "during": name, "step": end, "into": into})
            raise Stop(f"{self.over_reason()} (during robot.{name}(), {into} steps into it)") from None
        except R.NotFound as exc:
            raise CallFailed("NotFound", str(exc)) from None
        except (MotionError, Refused) as exc:
            raise CallFailed("ValueError", str(exc)) from None
        except TypeError as exc:
            if "argument" in str(exc):
                raise CallFailed("TypeError", f"robot.{name}: {exc}") from None
            raise
        finally:
            if hands is not None:
                self._carry(hands)

    def _hands(self) -> dict:
        """Per arm, what tells a close or a let-go: (grasp pose, whether the fingers close, whether they
        hold, the latest close that caught something)."""
        d = self.driver
        return {arm: (d.grasp_pose(arm), d.squeezing(arm), d.holding(arm) is True, d.caught[arm])
                for arm in self.rig.arms}

    def _carry(self, before: dict) -> None:
        """Tell the perception what a motion did with the hands: let go (the fingers opened - as the motion
        started -, closed fully, or closed anew) and closed on something."""
        d = self.driver
        for arm, (start, squeezing, holding, caught) in before.items():
            opened = squeezing and not d.squeezing(arm)
            anew = d.caught[arm] is not caught
            if opened or anew or (holding and d.holding(arm) is not True):
                self.carry.released(start if opened else d.grasp_pose(arm), arm)
            if anew and d.grasped[arm]:
                self.carry.grasped(d.grasp_pose(arm), arm)

    # -- motion ------------------------------------------------------------------------------------
    def _goto(self, arm, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None, path="auto",
              dry_run=False):
        spec = _goto_spec(xyz=xyz, by=by, pitch=pitch, yaw=yaw, roll=roll, grip=grip, path=path)
        if dry_run:  # True, or an earlier dry run to go on from (Driver.chain_goto)
            return self.driver.chain_goto(arm, _after(dry_run), **spec)
        move = self.driver.goto(arm, **spec)
        if self.held_width:
            self._receipt(move)
        if self.fingertips:
            self._look_at_tips(move)
            self._look_at_the_other(move)
        if not move.moved:
            # a request that cannot be carried out: an error, as for any other bad argument, so that the
            # motions after it in the cell do not run from the wrong place
            raise CallFailed("NotExecuted", str(move))
        return move

    def _both(self, left=None, right=None):
        specs = {}
        for arm, spec in (("left", left), ("right", right)):
            if spec == "home":
                specs[arm] = spec
                continue
            if not isinstance(spec, dict) or not spec:
                raise Refused(f"both: {arm} takes a dict of goto's arguments, {arm}=dict(xyz=(x, y, z), pitch=90) say, "
                              f"{arm}=dict(grip='close') for its gripper alone, or {arm}='home'; to move one arm only, use goto, "
                              "gripper or home")
            unknown = [str(key) for key in spec if key not in BOTH_ARGS]
            if unknown:
                raise Refused(f"both: {arm} has no {', '.join(unknown)}; it takes {', '.join(BOTH_ARGS)}")
            specs[arm] = spec if set(spec) == {"grip"} else _goto_spec(**spec)
        start = self.driver.actions
        done = self.driver.both(specs["left"], specs["right"], things=self._solids())
        for arm, part in done.items():
            if isinstance(part, R.Move) and self.held_width:
                self._receipt(part)
            if self.fingertips and not isinstance(part, R.PlannedGrip):
                self._look_at_tips(part, arm)
            part.steps_used = None  # said once, for both
        result = R.Both(left=done["left"], right=done["right"], steps=self.driver.actions - start, steps_used=self.snap.step)
        if any(isinstance(part, R.Move) and not part.moved or isinstance(part, R.Homing) and part.planned for part in done.values()):
            raise CallFailed("NotExecuted", str(result))
        return result

    def _mark(self, arm, points):
        if not isinstance(points, dict) or len(points) > MARKS_MAX:
            raise Refused(f"mark: name up to {MARKS_MAX} points, robot.mark('left', tip=(x, y, z), handle=(x, y, z)) say")
        points = {str(name)[:40]: tuple(float(v) for v in point_of(p)) for name, p in points.items()}
        return R.Marked(arm=arm, points=points, held=self.driver.mark(arm, points))

    def _reach(self, arm, xyz, *, pitch=None, yaw=None, roll=None):
        return self.driver.reach(arm, point_of(xyz), pitch=_num(pitch, "pitch"), yaw=_num(yaw, "yaw"),
                                 roll=_num(roll, "roll"))

    def _receipt(self, move: R.Move) -> None:
        """held_width: the width the hand holds at the end of a move that ran (the gap between the pads)."""
        d = self.driver
        if move.moved and d.carrying(move.arm):
            move.held_m = round(d.rig.gripper.gap(float(d.now.arms[move.arm].gripper), True), 4)
            was = d.caught_gap.get(move.arm)
            if was is not None and was - move.held_m > max(SHRUNK * was, SHRUNK_M):
                move.held_was = round(was, 4)

    def _look_at_tips(self, done: R.Move | R.Grip | R.Homing, arm: str | None = None) -> None:
        """fingertips: what the wrist picture shows between the fingertips of a gripper that ends closed fully, and
        whether something thin it held is gone.  ``arm``: which one, for a Homing."""
        arm, d = arm or done.arm, self.driver
        if isinstance(done, R.Move) and not done.moved or isinstance(done, R.Homing) and done.planned:
            return
        watch = self.tips[arm]
        if not d.squeezing(arm) or d.now.arms[arm].gripper > d.rig.gripper.closed:
            watch.reset()
            d.maybe_thin[arm] = d.sees_thin[arm] = False
            return
        picture, cam = self.pictures_now().get(f"{arm}_wrist"), self.cameras_now().get(f"{arm}_wrist")
        if picture is None or cam is None:
            return
        seen = read_tips(picture, cam, arm, self.snap.arms[arm])
        said, gone = watch.take(seen, d.grasp_pose(arm)[:3, 3], closing=isinstance(done, R.Grip))
        gone, watch.slipped = gone or watch.slipped, False
        d.maybe_thin[arm], d.sees_thin[arm] = watch.held is not False, watch.held is True
        self.log({"kind": "tips", "arm": arm, "seen": seen, "said": said, **({"gone": True} if gone else {})})
        if not isinstance(done, R.Homing):
            done.tips = said
        if isinstance(done, R.Grip) and said == "something":
            done.holding = True
        if gone and not isinstance(done, R.Grip):
            done.dropped = True
            done.notes.insert(0, f"the {arm}_wrist picture shows nothing between the fingertips any more: what they held "
                                 "has slipped out")
            d.marks[arm] = {}
            if isinstance(done, R.Move):
                done.turned, done.marks = None, {}

    def _look_at_the_other(self, move: R.Move) -> None:
        """fingertips: whether something thin that the hand at rest holds slipped out while ``move`` ran."""
        other, d = "right" if move.arm == "left" else "left", self.driver
        watch = self.tips[other]
        if not move.moved or watch.held is not True or not d.squeezing(other):
            return
        picture, cam = self.pictures_now().get(f"{other}_wrist"), self.cameras_now().get(f"{other}_wrist")
        if picture is None or cam is None:
            return
        _, gone = watch.take(read_tips(picture, cam, other, self.snap.arms[other]), d.grasp_pose(other)[:3, 3])
        if gone:
            watch.slipped = True  # (its own next motion reports it as dropped)
            d.maybe_thin[other] = d.sees_thin[other] = False
            move.notes.append(f"meanwhile the {other} hand lost what it held: its wrist picture shows nothing between the "
                              "fingertips any more")

    def _gripper(self, arm, opening, dry_run=False):
        if dry_run:
            return self.driver.chain_gripper(arm, opening, _after(dry_run), things=self._solids())
        grip = self.driver.gripper(arm, opening, things=self._solids())
        if self.fingertips:
            self._look_at_tips(grip)
        return grip

    def _home(self, arm="both"):
        done = self.driver.home(arm)
        if self.fingertips:
            for moved in done.arms:
                self._look_at_tips(done, moved)
        return done

    def _wait(self, n):
        try:
            n = int(n)
        except (TypeError, ValueError):
            raise Refused("wait(n): n is a whole number of steps, 1..200") from None
        moved = self.driver.wait(n)
        return R.Waited(steps=n, steps_used=self.snap.step, step_s=self.rig.step_s, moved_m=round(moved, 4))

    # -- perception ------------------------------------------------------------------------------
    def _need_scene(self):
        if self.scene is None:
            raise Refused("perception (find / measure / surface points) is not available in this run")
        return self.scene

    def _find(self, cam="head", text=None, *, at=None, points=None, labels=None, box=None):
        return self._need_scene().find(check_cam(cam), text, at=at, points=points, labels=labels, box=box)

    def _measure(self, target, *, cams="auto"):
        return self._need_scene().measure(target, cams=cams)

    def _to_world(self, cam, xy, *, z=None, pair=None):
        from ..vision.spots import to_world

        return to_world(self, check_cam(cam), xy, z=z, pair=pair)

    def _to_pixel(self, xyz, cam="head"):
        cam = check_cam(cam)
        px = self.cameras_now([cam])[cam].pixel(point_of(xyz))
        return None if px is None else (round(px[0], 1), round(px[1], 1))

    def _things(self):
        if self.scene is None:
            return R.ThingList()
        return R.ThingList(self.scene.things())

    def _solids(self) -> list[Solid]:
        """The measured Things as upright boxes, for the driver to know which of them a close caught (not those
        measured in a hand, which have moved with it)."""
        if self.scene is None:
            return []
        from ..vision.scene import DOUBTFUL

        solids = []
        for t in self.scene.things():
            if not t.found or t.center_xyz is None or t.size is None or t.top is None or t.on.startswith("held"):
                continue
            length, width, height = (float(v) for v in t.size)
            ring = t.round or t.grip_yaw is None
            solids.append(Solid(id=t.id, label=t.label, center=(float(t.center_xyz[0]), float(t.center_xyz[1])),
                                half=(length / 2, (length if ring else width) / 2),
                                heading=0.0 if t.grip_yaw is None else float(t.grip_yaw) - 90.0, round=ring,
                                bottom=float(t.on_z) if t.on_z is not None else float(t.top) - height,
                                top=float(t.top), views=len(t.views), step=t.step,
                                rough=t.agree < DOUBTFUL if t.agree is not None else (t.err_mm or 0.0) > ROUGH_MM))
        return solids

    # -- reading ---------------------------------------------------------------------------------
    def _task(self):
        start = {}
        for arm in self.rig.arms:
            pose = self.driver.start_pose[arm]
            start[arm] = (tuple(round(float(v), 3) for v in pose[:3, 3]), display_angles(pose[:3, :3]))
        return R.TaskInfo(instruction=self.snap.instruction, step=self.snap.step, start=start, end_state=self.end_state)

    def _state(self):
        arms = {}
        for arm in self.rig.arms:
            reading = self.snap.arms[arm]
            pose = slide(reading.flange, self.rig.grasp_reach)
            dist, turn = self.driver.home_offset(arm)
            holding = self.driver.holding(arm)
            width = (round(self.rig.gripper.gap(float(reading.gripper), True), 4)
                     if self.held_width and holding is True else None)
            thin = holding is False and self.driver.squeezing(arm) and self.tips[arm].held is True
            arms[arm] = R.ArmStatus(arm=arm, at=tuple(round(float(v), 4) for v in pose[:3, 3]),
                                    angles=display_angles(pose[:3, :3]), gripper=round(float(reading.gripper), 3),
                                    goal=float(self.driver.grip_goal[arm]), holding=True if thin else holding, thin=thin,
                                    joints=tuple(round(float(v), 4) for v in reading.joints),
                                    home_dist_m=dist, home_turn_deg=turn, width_m=width)
        return R.Status(step=self.snap.step, arms=arms)

    def _image(self, cam="head"):
        cam = check_cam(cam)
        image = self.pictures_now([cam]).get(cam)
        if image is None:
            raise Refused(f"no {cam} picture in the latest observation")
        return image.copy()

    def _camera(self, cam="head"):
        cam = check_cam(cam)
        return self.cameras_now([cam])[cam].info()

    def _look(self, cams="head", *, grid=False, marks=None, masks=None, crop=None, zoom=None, tile=False, note=None):
        names = list(CAMERAS) if cams in ("all", None) else [cams] if isinstance(cams, str) else list(cams)
        names = [check_cam(c) for c in names]
        if not names:
            raise Refused("look: name at least one camera")
        if crop is not None and len(names) > 1:
            raise Refused("look: crop applies to one camera at a time")
        cams_now = self.cameras_now(names)
        pictures = self.pictures_now(names)
        rendered, notes = [], []
        for cam in names:
            image = pictures.get(cam)
            if image is None:
                notes.append(f"no {cam} picture")
                continue
            outlines = self._outlines(masks, cam)
            camera = cams_now[cam]
            img, more = overlay.render(image, cam=cam, grid=bool(grid), marks=marks, outlines=outlines, crop=crop,
                                       zoom=zoom, project=lambda p, c=camera: c.pixel(point_of(p)))
            rendered.append((cam, img))
            notes += more
        if not rendered:
            raise Refused("look: none of those pictures is available")
        self.looked.update(dict.fromkeys((c for c, _ in rendered), self.snap))
        extras = [w for w, on in (("grid", grid), ("marks", marks), ("outlines", masks), ("crop", crop)) if on]
        what = ", ".join(c for c, _ in rendered) + (f" ({', '.join(extras)})" if extras else "")
        caption = f"look: {what}" + (f" — {note}" if note else "")
        if tile and len(rendered) > 1:
            self.attach("look", overlay.side_by_side([im for _, im in rendered]), caption + " (side by side)")
        else:
            for cam, img in rendered:
                self.attach("look", img, f"look: {cam}" + (f" ({', '.join(extras)})" if extras else "")
                            + (f" — {note}" if note else ""))
        return R.Picture(cams=[c for c, _ in rendered], what=what + (", side by side" if tile and len(rendered) > 1
                                                                    else ""), notes=notes)

    def pictures_shown(self) -> None:
        """The pictures robot.look took this turn, and the turn's results, have reached the model."""
        self.shown.update(self.looked)
        self.looked = {}
        self.driver.new_turn()

    def _outlines(self, masks, cam: str) -> list[tuple[np.ndarray, str]]:
        if masks is None:
            return []
        items = R.mask_items(masks)
        out = []
        for item in items:
            if isinstance(item, R.Mask):
                if item.cam == cam:
                    out.append((item.pixels, f"#{item.id} {item.label}"))
            elif isinstance(item, R.Thing):
                m = item.masks.get(cam)
                if m is not None:
                    out.append((m.pixels, f"T{item.id} {item.label}"))
            else:
                raise Refused("look(masks=...): give Masks (from find), Things (from measure) or a Thing's .masks")
        return out


def _after(dry_run):
    """goto's or gripper's dry_run: None (True: from where the robot is) or the id of the earlier
    dry run to go on from (a Move of goto(..., dry_run=...) or a PlannedGrip of gripper(..., dry_run=...))."""
    if isinstance(dry_run, (bool, int, float, np.bool_, np.number)):
        return None
    if isinstance(dry_run, (R.Move, R.PlannedGrip)):
        if not dry_run.dry_run:
            raise Refused("dry_run takes True or the result of an earlier dry run; this Move ran")
        if not dry_run.reached:
            raise Refused("that dry run was NOT reachable: there is nothing to go on from - change it first")
        if dry_run.chain is None:
            raise Refused("that dry run cannot be gone on from: make it again")
        return int(dry_run.chain)
    raise Refused("dry_run takes True or the result of an earlier dry run (a Move of goto(..., dry_run=...) or a "
                  "Grip of gripper(..., dry_run=...))")


def _goto_spec(xyz=None, by=None, pitch=None, yaw=None, roll=None, grip=None, path="auto") -> dict:
    """goto's arguments as the driver takes them."""
    return dict(xyz=None if xyz is None else point_of(xyz), by=by, pitch=_num(pitch, "pitch"), yaw=_num(yaw, "yaw"),
                roll=_num(roll, "roll"), grip=grip, path=path)


def point_of(value) -> np.ndarray:
    """A world point from a tuple, an array, a Spot or a Thing (its centre)."""
    if isinstance(value, R.Thing):
        value = value.center
    elif isinstance(value, R.Spot):
        if value.xyz is None:
            raise R.NotFound(f"the Spot has no world point: {value.warning}")
        value = value.xyz
    elif isinstance(value, R.ArmStatus):
        value = value.at
    try:
        p = np.asarray(value, float).reshape(-1)
    except (TypeError, ValueError):
        raise Refused("a world point is three numbers (x, y, z) in metres") from None
    if p.size != 3 or not np.all(np.isfinite(p)):
        raise Refused("a world point is three numbers (x, y, z) in metres")
    return p


def _num(v, name: str):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise Refused(f"{name} is a number of degrees") from None
    if not math.isfinite(f):
        raise Refused(f"{name} is a number of degrees")
    return f
