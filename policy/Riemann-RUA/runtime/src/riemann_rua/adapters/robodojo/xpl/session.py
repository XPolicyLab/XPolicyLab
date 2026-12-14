# SPDX-License-Identifier: Apache-2.0
# Compliance lineage and changes: docs/submission_compliance.md.
"""RoboDojo episode session connected via XPolicyLab's :class:`Bridge`."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from riemann_rua.adapters.robodojo.xpl.bridge import Bridge
from riemann_rua.adapters.session import Attach, Session
from riemann_rua.core.files import save_bytes
from riemann_rua.harness import prompts as cards
from riemann_rua.robot.control.chain import slide
from riemann_rua.adapters.robodojo.clean.ik import speed_named
from riemann_rua.adapters.robodojo.clean.host import RobotHost
from riemann_rua.robot.perception.cameras import cameras_for
from riemann_rua.adapters.robodojo.clean.state import CAMERAS, Snapshot, parse_obs

_ENDED = "The episode has ended."

_ROBODOJO_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": (
                "Run Python code in your persistent session (`robot`, `np` and `math` are defined; "
                "variables stay between calls). Returns what the code printed, the value of a final "
                "expression, and any error. Pictures from robot.look() follow the result."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Python code to run."}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "End the episode when you have completed the task or cannot make further progress.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["done", "keep_partial", "stuck"],
                        "description": (
                            "done: the task requirements are satisfied; keep_partial: stopping to preserve "
                            "partial progress; stuck: cannot make further progress."
                        ),
                    },
                    "summary": {"type": "string", "description": "Brief summary of the final scene state."},
                },
                "required": ["status", "summary"],
            },
        },
    },
]

_ROBODOJO_NUDGE = (
    "Continue with the python tool, or call finish when you have completed the task or cannot make further progress."
)


class _OfficialRobotHost(RobotHost):
    def over_reason(self) -> str:
        return _ENDED


class RoboDojoSession(Session):
    bench = "robodojo"
    proxy = "riemann_rua.adapters.robodojo.clean.proxy"

    def __init__(self, bridge: Bridge, info: dict[str, Any], *, episode_id: str | None = None):
        super().__init__(info)
        self.bridge = bridge
        self.episode_id = episode_id
        self.host: RobotHost | None = None
        self.first: Snapshot | None = None
        self.rec = None
        self._state = self._snapshot = None
        self._events: list[tuple[str, dict[str, Any]]] = []

    def open(self, settings, rec, attach: Attach) -> None:
        self.rec = rec
        seq, obs = self.bridge.latest()
        if obs is None:
            raise RuntimeError("no observation to start from")
        first = parse_obs(obs, seq)
        self._log_state(seq, obs, None)
        scene = self._scene(settings)
        host_type = _OfficialRobotHost if self.episode_id is not None else RobotHost
        self.host = host_type(
            self.bridge,
            first,
            scene=scene,
            log=rec.event,
            attach=attach,
            on_step=self._log_state,
            speed=speed_named(settings.motion),
        )
        self.first = first
        self.perception = scene is not None
        if self.episode_id is not None:
            self._state = self._state_from_snapshot(first)

    def _scene(self, settings):
        if not getattr(settings, "local_seg", True):
            return None
        try:
            from riemann_rua.adapters.robodojo.clean.scene import Scene
        except ImportError:
            return None
        try:
            return Scene(log=self.rec.event)
        except Exception as exc:  # noqa: BLE001
            self.errors.append(f"perception unavailable: {exc}")
            self.rec.event({"kind": "perception_unavailable", "error": str(exc)})
            return None

    def conclude(self, timeout_s: float) -> dict | None:
        verdict = None
        if not self.bridge.over:
            self.bridge.finish()
            verdict = self.bridge.wait_verdict(timeout_s)
        return verdict or self.bridge.verdict

    @property
    def over(self) -> bool:
        return self.bridge.over

    @property
    def verdict(self) -> dict | None:
        return self.bridge.verdict

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        result = self.host.dispatch(name, args, kwargs)
        if self.episode_id is not None and name in {"find", "measure"}:
            snapshot = self.public_snapshot()
            if snapshot:
                self._events.append(("observation", snapshot))
        return result

    def card(self, settings) -> tuple[str, dict]:
        del settings
        text, used = cards.task_card(self.first)
        used["camera_calibration"] = "static_robodojo_head_and_wrist_fk"
        return text, used

    def start_pictures(self) -> list[tuple[str, np.ndarray]]:
        return [(cam, self.first.images[cam]) for cam in CAMERAS if cam in self.first.images]

    @property
    def step(self) -> int | None:
        return self.host.snap.step if self.host else None

    @property
    def step_limit(self) -> int | None:
        return None

    @property
    def instruction(self) -> str | None:
        return self.host.snap.instruction if self.host else None

    def frames(self) -> dict[str, np.ndarray]:
        return self.host.snap.images

    def tools(self) -> list[dict[str, Any]]:
        return _ROBODOJO_TOOLS

    def nudge_text(self) -> str:
        return _ROBODOJO_NUDGE

    def finished_text(self) -> str:
        return "Finishing: the episode will end now."

    def over_text(self) -> str:
        return _ENDED

    def result_fields(self, verdict: dict) -> dict[str, Any]:
        del verdict
        return {"instruction": self.instruction}

    def public_state(self):
        return deepcopy(self._state)

    def _state_from_snapshot(self, snapshot: Snapshot) -> dict[str, Any]:
        arms = {}
        for arm, reading in snapshot.arms.items():
            pose = slide(reading.flange, self.host.rig.grasp_reach)
            quaternion = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
            arms[arm] = {
                "pose": {"position_m": pose[:3, 3].tolist(), "quaternion_wxyz": quaternion.tolist()},
                "joints": reading.joints.tolist(),
                "applied_opening_fraction": reading.gripper,
                "pose_reference": "riemann_rua_grasp_point",
                "pose_axes": {"x": "approach", "y": "jaw_closing", "z": "approach_cross_jaw"},
                "pose_source": "observed_xpolicylab_link6",
            }
        return {
            "episode_id": self.episode_id,
            "state_version": snapshot.step,
            "counters": {"native_actions": snapshot.step},
            "pose_frame": "RoboDojo_world",
            "arms": arms,
        }

    def public_sdk_descriptor(self):
        frame = self._state["pose_frame"]
        move = {
            "frame_id": frame,
            "tcp_frame": "riemann_rua_grasp_point",
            "pose_reference": "grasp_point",
            "position_unit": "m",
            "angle_unit": "degree",
            "orientation_convention": "robot.goto pitch/yaw/roll in world frame",
            "flange_to_grasp_x_m": float(self.host.rig.grasp_reach),
            "target_types": ["Thing", "Spot", "ArmStatus"],
        }
        geometry = {"frame_id": frame, "position_unit": "m", "frame_argument": "implicit"}
        perception = {"image": {}, "look": {}, "camera": {}, "to_world": geometry, "to_pixel": geometry}
        if self.perception:
            perception.update(find={}, measure={})
        return {
            "episode_id": self.episode_id,
            "frame_id": frame,
            "perception": perception,
            "arms": {
                arm: {
                    "arm_argument": "explicit",
                    "move_to": move,
                    "gripper": {"opening_unit": "fraction_0_closed_1_open"},
                }
                for arm in self.host.rig.arms
            },
        }

    def public_snapshot(self):
        if self.episode_id is None or self.host is None:
            return None
        if self._snapshot is None:
            from PIL import Image

            snap = self.host.snap
            ident = f"{self.episode_id}-xpl-obs-{snap.seq:06d}"
            folder = self.rec.dir / "xpolicy-observations" / f"{snap.seq:06d}"
            frames = {}
            cameras = cameras_for(snap)
            for name, rgb in snap.images.items():
                path = folder / f"{name}.png"
                with BytesIO() as buffer:
                    Image.fromarray(rgb).save(buffer, format="PNG")
                    data = buffer.getvalue()
                save_bytes(path, data)
                camera = cameras[name]
                k = [[camera.fx, 0.0, camera.cx], [0.0, camera.fy, camera.cy], [0.0, 0.0, 1.0]]
                optical = camera.pose @ np.diag([1.0, -1.0, -1.0, 1.0])
                frames[name] = {
                    "rgb_path": str(path.resolve()),
                    "rgb_sha256": sha256(data).hexdigest(),
                    "width": rgb.shape[1],
                    "height": rgb.shape[0],
                    "K": k,
                    "T_episode_camera": optical.tolist(),
                    "calibration_source": "static_robodojo_fk",
                }
            self._snapshot = {
                "snapshot_id": ident,
                "episode_id": self.episode_id,
                "state_version": snap.step,
                "frames": frames,
            }
        return deepcopy(self._snapshot)

    def drain_public_events(self):
        events, self._events = self._events, []
        return events

    def close(self):
        if self.host is not None and self.host.scene is not None:
            self.host.scene.close()

    def _log_state(self, seq: int, obs: dict[str, Any], action: dict | None) -> None:
        state = obs.get("state") or {}
        record: dict[str, Any] = {"seq": seq, "step": seq}
        for key, value in state.items():
            if key.endswith(("_arm_joint_state", "_ee_pose", "_ee_joint_state")):
                record[key] = [round(float(v), 5) for v in np.asarray(value, float).reshape(-1)]
        if action is not None:
            record["action"] = {k: [round(float(v), 5) for v in np.asarray(vals).reshape(-1)] for k, vals in action.items()}
            record["action_status"] = "dispatched_unacknowledged" if not obs else "acknowledged"
        self.rec.state(record)
        if self.episode_id is None or action is None or self.host is None:
            return
        before, after = self._state, self._state_from_snapshot(self.host.snap)
        self._snapshot = None
        self._state = after
        if before is not None and before["state_version"] is not None and after["state_version"] == before["state_version"] + 1:
            request_id = f"{self.episode_id}-xpl-action-{after['state_version']:06d}"
            self._events.append((
                "action",
                {
                    "method": "xpolicylab_joint_step",
                    "request_id": request_id,
                    "arguments": {"action": {key: [float(v) for v in np.asarray(vals).reshape(-1)] for key, vals in action.items()}},
                    "receipt": {
                        "before": before,
                        "after": after,
                        "native_actions": 1,
                        "stop_reason": "next_observation_acknowledged",
                    },
                },
            ))
