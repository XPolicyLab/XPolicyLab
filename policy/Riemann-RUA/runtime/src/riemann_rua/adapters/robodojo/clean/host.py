# SPDX-License-Identifier: Apache-2.0
# Compliance lineage and changes: docs/submission_compliance.md.
"""Host side of ``robot.*``: owns the motion driver, camera models, and pure-RGB perception."""

from __future__ import annotations

import math
from typing import Any, Callable, TYPE_CHECKING

import numpy as np

from riemann_rua.core.runtime.kernel import CallFailed, Stop
from riemann_rua.robot import results as R
from riemann_rua.robot.control.chain import slide
from riemann_rua.adapters.robodojo.clean.driver import CLEAN_ROBODOJO, Driver, EpisodeOver, MotionError, display_angles
from riemann_rua.robot.control.rig import ROBODOJO, Rig
from riemann_rua.robot.errors import Refused
from riemann_rua.robot.perception import overlay
from riemann_rua.robot.perception.cameras import cameras_for, check_cam
from riemann_rua.adapters.robodojo.clean.state import CAMERAS, Snapshot, parse_obs

if TYPE_CHECKING:
    from riemann_rua.adapters.robodojo.xpl.bridge import Bridge

PUBLIC = (
    "goto", "goto_points", "rotate_around_pivot", "park", "gripper", "home", "hold", "wait",
    "find", "measure", "to_world", "to_pixel",
    "task", "state", "image", "look", "camera", "things",
)
MOTIONS = ("goto", "goto_points", "rotate_around_pivot", "park", "gripper", "home", "hold", "wait")


def describe_verdict(verdict: dict | None) -> str:
    v = verdict or {}
    if v.get("abandoned"):
        return "the evaluation stopped this episode"
    return "the episode has ended"


from riemann_rua.adapters.robodojo.clean.proxy import _CleanStatus, _CleanTaskInfo


class RobotHost:
    def __init__(
        self,
        bridge: Bridge | None,
        first: Snapshot,
        *,
        scene=None,
        log: Callable[[dict], None] | None = None,
        attach: Callable[[str, np.ndarray, str], None] | None = None,
        on_step: Callable[[int, dict, dict], None] | None = None,
        speed=None,
        rig: Rig = CLEAN_ROBODOJO,
    ):
        self.bridge = bridge
        self.snap = first
        self._official_instruction: str | None = first.detailed_instruction
        self.shown: dict[str, Snapshot] = dict.fromkeys(first.images, first)
        self.looked: dict[str, Snapshot] = {}
        self.log = log or (lambda event: None)
        self.attach = attach or (lambda kind, image, caption: None)
        self.on_step = on_step or (lambda seq, obs, action: None)
        self.rig = rig
        self.driver = Driver(self, first, log=self.log, speed=speed, rig=rig)
        self.scene = scene
        self.verdict: dict | None = None
        self.carry = None
        if scene is not None:
            self.bind_scene(scene)

    def bind_scene(self, scene) -> None:
        scene.bind(self)
        self.carry = scene

    def over(self) -> bool:
        return self.verdict is not None or (self.bridge is not None and self.bridge.over)

    def over_reason(self) -> str:
        if self.verdict is None and self.bridge is not None:
            self.verdict = self.bridge.verdict or {}
        return describe_verdict(self.verdict)

    def pictures_now(self, cams=None) -> dict[str, np.ndarray]:
        del cams
        return self.snap.images

    def cameras_now(self, cams=None) -> dict:
        del cams
        return cameras_for(self.snap)

    # -- driver link -----------------------------------------------------------------------------
    def act(self, action: dict) -> Snapshot:
        try:
            seq, obs = self.bridge.act(action)
        except EpisodeOver as exc:
            if getattr(exc, "dispatched", True):
                self.on_step(self.snap.seq + 1, {}, action)
            raise
        self.snap = parse_obs(obs, seq, previous=self.snap)
        if self._official_instruction is None and self.snap.detailed_instruction:
            self._official_instruction = self.snap.detailed_instruction
        self.on_step(seq, obs, action)
        return self.snap

    # -- dispatch --------------------------------------------------------------------------------
    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        if self.over():
            raise Stop(self.over_reason())
        if name not in PUBLIC:
            raise CallFailed("RobotError", f"robot has no '{name}'")
        method = getattr(self, "_" + name)
        start_actions = self.driver.actions
        hands = self._hands() if self.carry is not None and name in MOTIONS else None
        try:
            return method(*args, **kwargs)
        except EpisodeOver as exc:
            self.verdict = exc.verdict or {}
            into = self.driver.actions - start_actions
            self.log({"kind": "verdict", "during": name, "into": into})
            raise Stop(f"{self.over_reason()} (during robot.{name}(), {into} steps into call)") from None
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
        d = self.driver
        return {
            arm: (d.grasp_pose(arm), d.squeezing(arm), d.holding(arm) is True, d.caught[arm])
            for arm in self.rig.arms
        }

    def _carry(self, before: dict) -> None:
        d = self.driver
        for arm, (start, squeezing, holding, caught) in before.items():
            opened = squeezing and not d.squeezing(arm)
            anew = d.caught[arm] is not caught
            if opened or anew or (holding and d.holding(arm) is not True):
                self.carry.released(start if opened else d.grasp_pose(arm), arm)
            if anew and d.grasped[arm]:
                self.carry.grasped(d.grasp_pose(arm), arm, None)

    # -- motion ----------------------------------------------------------------------------------
    def _goto(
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
        move = self.driver.goto(
            arm,
            None if xyz is None else point_of(xyz),
            by=by,
            pitch=_num(pitch, "pitch"),
            yaw=_num(yaw, "yaw"),
            roll=_num(roll, "roll"),
            grip=grip,
            path=path,
            dry_run=bool(dry_run),
            contact=bool(contact),
            gentle=bool(gentle),
        )
        if not move.moved and not move.dry_run:
            raise CallFailed("NotExecuted", str(move))
        return move

    def _gripper(self, arm, opening):
        return self.driver.gripper(arm, opening)

    def _goto_points(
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
        from riemann_rua.robot.perception import vlm_geom

        try:
            xyz, pitch, yaw, roll = vlm_geom.pose_from_points(target_points, orientation_point, region=region)
        except ValueError as exc:
            raise Refused(f"goto_points: {exc}") from None
        return self._goto(
            arm, xyz, pitch=pitch, yaw=yaw, roll=roll, grip=grip, path=path,
            dry_run=dry_run, contact=contact, gentle=gentle,
        )

    def _rotate_around_pivot(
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
        from riemann_rua.robot.perception import vlm_geom

        state = self._state()
        if arm not in state.arms:
            raise Refused(f"rotate_around_pivot: arm must be one of {', '.join(self.rig.arms)}, not {arm!r}")
        arm_st = state.arms[arm]
        try:
            xyz, pitch, yaw, roll = vlm_geom.pivot_pose(
                arm_st.at, *arm_st.angles,
                axis_world=axis_world, angle_deg=angle_deg, pivot_xyz=pivot_xyz,
            )
        except ValueError as exc:
            raise Refused(f"rotate_around_pivot: {exc}") from None
        return self._goto(
            arm, xyz, pitch=pitch, yaw=yaw, roll=roll, grip=grip, path=path,
            dry_run=dry_run, contact=contact, gentle=gentle,
        )

    def _park(self, arm="both"):
        return self._home(arm)

    def _home(self, arm="both"):
        return self.driver.home(arm)

    def _hold(self, n=1):
        return self._wait(n)

    def _wait(self, n=1):
        try:
            n = int(n)
        except (TypeError, ValueError):
            raise Refused("wait(n): n must be an integer in 1..200") from None
        steps = self.driver.wait(n)
        return R.Waited(steps=steps, step_s=self.rig.step_s)

    # -- perception ------------------------------------------------------------------------------
    def _need_scene(self):
        if self.scene is None:
            from riemann_rua.adapters.robodojo.clean.scene import Scene

            self.scene = Scene(log=self.log)
            self.bind_scene(self.scene)
        return self.scene

    def _find(self, cam="head", text=None, *, at=None, points=None, labels=None, box=None):
        return self._need_scene().find(check_cam(cam), text, at=at, points=points, labels=labels, box=box)

    def _measure(self, target, *, cams="auto"):
        return self._need_scene().measure(target, cams=cams)

    def _to_world(self, cam, xy, *, z=None, pair=None):
        from riemann_rua.robot.perception.spots import to_world

        return to_world(self, check_cam(cam), xy, z=z, pair=pair)

    def _to_pixel(self, xyz, cam="head", *, frame_id=None):
        del frame_id
        if isinstance(xyz, str) and not isinstance(cam, str):
            xyz, cam = cam, xyz
        cam = check_cam(cam)
        if isinstance(xyz, np.ndarray) and xyz.ndim == 2 and xyz.shape[1] == 3:
            return [self._to_pixel(row, cam) for row in xyz]
        if (
            isinstance(xyz, (list, tuple))
            and len(xyz) > 0
            and isinstance(xyz[0], (list, tuple, np.ndarray, R.Spot, R.Thing, R.ArmStatus))
        ):
            if isinstance(xyz[0], (R.Spot, R.Thing, R.ArmStatus)):
                return [self._to_pixel(row, cam) for row in xyz]
            arr = np.asarray(xyz, dtype=float)
            if arr.ndim == 2 and arr.shape[1] == 3:
                return [self._to_pixel(row, cam) for row in xyz]
        px = self.cameras_now([cam])[cam].pixel(point_of(xyz))
        return None if px is None else (round(px[0], 1), round(px[1], 1))

    def _things(self):
        if self.scene is None:
            return R.ThingList()
        return R.ThingList(self.scene.things())

    # -- reading ---------------------------------------------------------------------------------
    def _task(self):
        start = {}
        for arm in self.rig.arms:
            pose = self.driver.start_pose[arm]
            start[arm] = (tuple(round(float(v), 3) for v in pose[:3, 3]), display_angles(pose[:3, :3]))
        official_detail = self._official_instruction or self.snap.detailed_instruction
        return _CleanTaskInfo(
            instruction=self.snap.instruction,
            step=self.snap.step,
            step_limit=None,
            start=start,
            detailed_instruction=official_detail,
        )

    def _state(self):
        arms = {}
        for arm in self.rig.arms:
            reading = self.snap.arms[arm]
            pose = slide(reading.flange, self.rig.grasp_reach)
            dist, turn = self.driver.home_offset(arm)
            arms[arm] = R.ArmStatus(
                arm=arm,
                at=tuple(round(float(v), 4) for v in pose[:3, 3]),
                angles=display_angles(pose[:3, :3]),
                gripper=round(float(reading.gripper), 3),
                goal=float(self.driver.grip_goal[arm]),
                holding=self.driver.holding(arm),
                joints=tuple(round(float(v), 4) for v in reading.joints),
                home_dist_m=dist,
                home_turn_deg=turn,
            )
        return _CleanStatus(step=self.snap.step, step_limit=None, arms=arms)

    def _image(self, cam="head"):
        cam = check_cam(cam)
        image = self.pictures_now([cam]).get(cam)
        if image is None:
            raise Refused(f"no {cam} picture in the latest observation")
        return image.copy()

    def _camera(self, cam="head"):
        cam = check_cam(cam)
        return self.cameras_now([cam])[cam].info()

    def _look(
        self,
        cams="head",
        *,
        grid=False,
        marks=None,
        masks=None,
        crop=None,
        zoom=None,
        tile=False,
        note=None,
    ):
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
            use_grid = bool(grid) or (crop is not None)
            img, more = overlay.render(
                image, cam=cam, grid=use_grid, marks=marks, outlines=outlines, crop=crop,
                zoom=zoom, project=lambda p, c=camera: c.pixel(point_of(p)),
            )
            rendered.append((cam, img))
            notes += more
        if not rendered:
            raise Refused("look: none of those pictures is available")
        self.looked.update(dict.fromkeys((c for c, _ in rendered), self.snap))
        extras = [
            w for w, on in (("grid", bool(grid) or (crop is not None)), ("marks", marks), ("outlines", masks), ("crop", crop))
            if on
        ]
        what = ", ".join(c for c, _ in rendered) + (f" ({', '.join(extras)})" if extras else "")
        meta_list = []
        for cam, img in rendered:
            c_obj = cams_now[cam]
            pos = tuple(round(float(v), 3) for v in c_obj.position)
            look_dir = tuple(round(float(v), 3) for v in c_obj.axis)
            right_dir = tuple(round(float(v), 2) for v in c_obj.pose[:3, 0])
            up_dir = tuple(round(float(v), 2) for v in c_obj.pose[:3, 1])
            res_str = (
                "crop on full 640x480px (grid labels are full-image (u, v) pixel coords)"
                if crop is not None
                else f"native {img.shape[1]}x{img.shape[0]}px"
            )
            pinch_str = ""
            if "wrist" in cam:
                try:
                    arm_key = "left" if "left" in cam else "right"
                    tcp_p = np.asarray(self.driver.grasp_pose(arm_key)[:3, 3], float)
                    tz = float(self.rig.table_z)
                    p_tcp_px = c_obj.pixel(tcp_p)
                    p_tbl_px = c_obj.pixel(np.array([tcp_p[0], tcp_p[1], tz], float))
                    parts_px = []
                    if p_tcp_px is not None:
                        parts_px.append(f"pinch_px=({int(round(p_tcp_px[0]))},{int(round(p_tcp_px[1]))})")
                    if p_tbl_px is not None:
                        parts_px.append(f"table_below_tcp_px=({int(round(p_tbl_px[0]))},{int(round(p_tbl_px[1]))})")
                    if parts_px:
                        pinch_str = " | " + " ".join(parts_px)
                except Exception:
                    pass
            cam_meta = (
                f"{res_str} | cam_at={pos} looking={look_dir} "
                f"img_right={right_dir} img_up={up_dir}{pinch_str}"
            )
            meta_list.append((cam, img, cam_meta))
            notes.append(f"{cam}: {cam_meta}")
        if tile and len(meta_list) > 1:
            tiled = overlay.side_by_side([img for _, img, _ in meta_list])
            cap = (
                f"look: {what} [tiled side-by-side]"
                + (f" — {note}" if note else "")
            )
            self.attach("look", tiled, cap)
        else:
            for cam, img, cam_meta in meta_list:
                cap = (
                    f"look: {cam}"
                    + (f" ({', '.join(extras)})" if extras else "")
                    + f" [{cam_meta}]"
                    + (f" — {note}" if note else "")
                )
                self.attach("look", img, cap)
        try:
            st = self._state()
            notes.append("proprioception: " + " | ".join(str(st).splitlines()))
        except Exception:
            pass
        return R.Picture(cams=[c for c, _ in rendered], what=what, notes=notes)

    def pictures_shown(self) -> None:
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
                raise Refused("look(masks=...): pass Masks (from find), Things (from measure), or a Thing's .masks")
        return out


def point_of(value) -> np.ndarray:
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
        raise Refused("a world point must be three numbers (x, y, z) in metres") from None
    if p.size != 3 or not np.all(np.isfinite(p)):
        raise Refused("a world point must be three numbers (x, y, z) in metres")
    return p


def _num(v, name: str):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise Refused(f"{name} must be a number of degrees") from None
    if not math.isfinite(f):
        raise Refused(f"{name} must be a number of degrees")
    return f
