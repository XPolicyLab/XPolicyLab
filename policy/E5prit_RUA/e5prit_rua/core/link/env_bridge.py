"""In-process and WebSocket RPC bridges adapting simulator payloads to EnvInterface."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from e5prit_rua.core.robot import calibration as _cal
from e5prit_rua.core.robot import schema as _schema
from e5prit_rua.core.robot.arx_kinematics import DualArxKinematics, DualArxPlanner
from e5prit_rua.core.robot.transforms import Pose as _Pose

FrameSink = Callable[[_schema.Observation], None]
_ALLOWED_CAL_MODES = frozenset(("constant", "none"))


def _validate_rgb_array(raw_frame: Any, cam_id: str) -> np.ndarray:
    arr = np.asarray(raw_frame)
    invalid_dims = arr.ndim != 3 or arr.shape[2] < 3
    if invalid_dims or arr.dtype != np.uint8:
        raise ValueError(f"{cam_id}: expected HxWx3 uint8 RGB tensor, got shape={arr.shape}, dtype={arr.dtype}")
    return np.ascontiguousarray(arr[:, :, :3])


def _parse_arm_readings(
    state_map: Mapping[str, Any], arms: Sequence[str], jaw_cache: dict[str, float],
    model: Optional[DualArxKinematics] = None,
) -> dict[str, _schema.ArmState]:
    readings: dict[str, _schema.ArmState] = {}
    for arm_id in arms:
        jaw_arr = np.asarray(state_map[f"{arm_id}_ee_joint_state"], dtype=np.float64)
        opening = float(jaw_arr.reshape(-1)[0])
        joints = np.asarray(state_map[f"{arm_id}_arm_joint_state"], dtype=np.float64).reshape(-1)
        pose_key = f"{arm_id}_ee_pose"
        if pose_key in state_map:
            pose = _Pose.from_array(np.asarray(state_map[pose_key], dtype=np.float64))
        elif model is not None:
            pose = model.fk(arm_id, joints)
        else:
            raise KeyError(pose_key)
        cmd_jaw = jaw_cache.setdefault(arm_id, opening)
        readings[arm_id] = _schema.ArmState(
            ee_pose=pose, joints=joints, gripper_command=cmd_jaw, gripper_opening=opening,
        )
    return readings


def _apply_calibration_overrides(
    cal_map: dict[str, _cal.RigOptics], raw_cal: Any,
    cam_links: Mapping[str, str], native_rgb: Mapping[str, np.ndarray],
) -> None:
    if not isinstance(raw_cal, Mapping):
        return
    for raw_k, entry in raw_cal.items():
        key_str = str(raw_k)
        native_key = cam_links.get(key_str, key_str)
        if native_key not in native_rgb or not isinstance(entry, Mapping):
            continue
        ext_tag = "extrinsics_world" if "extrinsics_world" in entry else "extrinsics"
        if "intrinsics" not in entry or ext_tag not in entry:
            continue
        rows, cols = native_rgb[native_key].shape[:2]
        wh = (int(cols), int(rows))
        k_mat = _cal.validate_intrinsics(np.asarray(entry["intrinsics"], dtype=np.float64), wh, native_key)
        t_mat = _cal.validate_rigid(np.asarray(entry[ext_tag], dtype=np.float64), native_key)
        cal_map[native_key] = _cal.RigOptics(intrinsics=k_mat, extrinsics=t_mat, size=wh)


def _extract_stream_rgb(entry: Any) -> Any:
    if isinstance(entry, Mapping):
        if "color" in entry:
            return entry["color"]
        if "rgb" in entry:
            return entry["rgb"]
        raise KeyError("camera entry missing 'color'/'rgb' image array")
    return entry


def _assemble_cameras(
    raw_obs: Mapping[str, Any], cam_links: Mapping[str, str],
    arm_map: Mapping[str, _schema.ArmState], cal_mode: str,
) -> dict[str, _schema.CameraFrame]:
    vision = raw_obs.get("vision") or {}
    native_rgb: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for logical, native in cam_links.items():
        if native in vision:
            raw_entry = vision[native]
        elif logical in vision:
            raw_entry = vision[logical]
        else:
            missing.append(native)
            continue
        native_rgb[native] = _validate_rgb_array(_extract_stream_rgb(raw_entry), native)
    if missing:
        raise KeyError(f"missing mandatory camera streams: {missing}")
    cal_map: dict[str, _cal.RigOptics] = {}
    if cal_mode == "constant":
        poses = {arm_id: st.ee_pose for arm_id, st in arm_map.items()}
        cal_map = _cal.build_rig_optics(poses, native_rgb)

    _apply_calibration_overrides(cal_map, raw_obs.get("camera_calibration"), cam_links, native_rgb)
    frames: dict[str, _schema.CameraFrame] = {}
    for logical, native in cam_links.items():
        optics = cal_map.get(native)
        frames[logical] = _schema.CameraFrame(
            name=logical, rgb=native_rgb[native], depth=None,
            intrinsics=None if optics is None else optics.intrinsics,
            extrinsics=None if optics is None else optics.extrinsics,
        )
    return frames


def _filter_prompt_fields(raw_obs: Mapping[str, Any]) -> tuple[str, str, dict[str, str]]:
    extra = raw_obs.get("extra_info")
    detailed_extra = str(extra.get("detailed_instruction") or "").strip() if isinstance(extra, Mapping) else ""
    detailed = detailed_extra or str(raw_obs.get("detailed_instruction") or "").strip()
    allowed = dict(detailed_instruction=detailed) if detailed else {}
    primary = detailed or str(raw_obs.get("instruction") or "").strip()
    return primary, detailed, allowed


def _pack_single_arm(
    arm_id: str, cmd: _schema.ArmCommand, joint_mode: bool, kin: DualArxKinematics,
) -> dict[str, np.ndarray]:
    if joint_mode:
        body = {f"{arm_id}_arm_joint_state": np.asarray(cmd.joints, dtype=np.float64)}
    else:
        pose = cmd.ee_pose if cmd.ee_pose is not None else kin.fk(arm_id, cmd.joints)
        body = {f"{arm_id}_ee_pose": np.asarray(pose.array(), dtype=np.float64)}
    body[f"{arm_id}_ee_joint_state"] = np.array([float(np.clip(cmd.gripper, 0.0, 1.0))], dtype=np.float64)
    return body


def _store_latched_targets(
    arms: Sequence[str], commands: Mapping[str, _schema.ArmCommand],
    jaw_cache: dict[str, float], q_cache: dict[str, np.ndarray],
) -> None:
    for arm_id in arms:
        cmd = commands[arm_id]
        jaw_cache[arm_id] = float(np.clip(cmd.gripper, 0.0, 1.0))
        if cmd.joints is not None:
            q_cache[arm_id] = np.asarray(cmd.joints, dtype=np.float64).copy()


class _BridgeCore(_schema.EnvInterface):
    """Base adapter encapsulating kinematics setup, allowlist filtering, and hold logic."""

    supports_reset = False

    def __init__(self, *, task: str, calibration: str = "constant", frame_sink: Optional[FrameSink] = None) -> None:
        if calibration not in _ALLOWED_CAL_MODES:
            raise ValueError(f"invalid calibration {calibration!r}; expected constant or none")
        self.task = str(task or "unknown")
        self.calibration_mode = calibration
        self.frame_sink = frame_sink
        self.model = DualArxKinematics()
        self.planner = DualArxPlanner(self.model)
        self.profile: _schema.EmbodimentSpec = _cal.build_arx_spec(self.planner)

        self._jaw_targets: dict[str, float] = {}
        self._latched_q: dict[str, np.ndarray] = {}
        self._episode_over = False
        self._end_reason: Optional[str] = None
        self._step_counter = 0
        self._mount_fit: dict[str, dict[str, Any]] = {}
        self._latest_obs: _schema.Observation

    def close(self) -> None:
        return None

    def reset(self) -> _schema.Observation:
        raise RuntimeError("reset is disabled during live rollout evaluation")

    def observe(self) -> _schema.Observation:
        return self._latest_obs

    def budget(self) -> _schema.Budget:
        return _schema.Budget(int(self._step_counter), None)

    def detailed_instruction(self) -> str:
        return self._latest_obs.detailed_instruction

    def instruction(self) -> str:
        return self._latest_obs.detailed_instruction or self._latest_obs.instruction

    def evaluation(self) -> dict[str, Any]:
        return dict(
            task=self.task, official=True, episode_over=self._episode_over,
            reason=self._end_reason, budget=self.budget().as_dict(),
            mount_calibration=dict(self._mount_fit),
        )

    def _notify_sink(self, obs: _schema.Observation) -> None:
        if self.frame_sink is not None:
            self.frame_sink(obs)

    def _seed_initial_state(self, raw_obs: Mapping[str, Any]) -> None:
        obs0 = self.convert_observation(raw_obs, tick=0)
        self._latest_obs = obs0
        self._latched_q = {aid: np.asarray(st.joints, dtype=np.float64).copy() for aid, st in obs0.arms.items()}
        samples = {aid: (st.joints, st.ee_pose) for aid, st in obs0.arms.items()}
        self._mount_fit = self.model.calibrate_from_proprioception(samples)
        _cal.sync_spec_workspace(self.profile, self.model)
        self._notify_sink(obs0)

    def convert_observation(self, raw: Mapping[str, Any], *, tick: Optional[int] = None) -> _schema.Observation:
        """Convert a raw simulator mapping into an allowlisted Observation."""
        arms = _parse_arm_readings(raw["state"], self.profile.arms, self._jaw_targets, model=self.model)
        cams = _assemble_cameras(raw, self.profile.cameras, arms, self.calibration_mode)
        primary, detailed, meta = _filter_prompt_fields(raw)
        tick_val = int(self._step_counter if tick is None else tick)
        return _schema.Observation(
            tick=tick_val, arms=arms, cameras=cams,
            instruction=primary, detailed_instruction=detailed, extra_info=meta,
        )

    def build_native_action(self, commands: Mapping[str, _schema.ArmCommand]) -> dict[str, np.ndarray]:
        """Translate per-arm commands into native simulator action arrays."""
        need, got = set(self.profile.arms), set(commands)
        if got != need:
            raise ValueError(f"expected arms {sorted(need)}, received {sorted(got)}")
        joint_mode = all(commands[aid].joints is not None for aid in self.profile.arms)
        action: dict[str, np.ndarray] = {}
        for aid in self.profile.arms:
            action.update(_pack_single_arm(aid, commands[aid], joint_mode, self.model))
        return action

    def locked_hold_commands(self) -> dict[str, _schema.ArmCommand]:
        """Construct joint-hold commands reflecting the latest latched targets."""
        holds: dict[str, _schema.ArmCommand] = {}
        for aid, st in self._latest_obs.arms.items():
            jaw = self._jaw_targets.get(aid, st.gripper_command)
            q_ref = self._latched_q.get(aid, np.asarray(st.joints, dtype=np.float64)).copy()
            holds[aid] = _schema.ArmCommand(ee_pose=None, gripper=jaw, joints=q_ref)
        return holds

    def locked_hold_action(self) -> dict[str, np.ndarray]:
        """Serialize latched hold commands into a native action dictionary."""
        return self.build_native_action(self.locked_hold_commands())


class RpcEnvBridge(_BridgeCore):
    """Synchronized bridge linking a WebSocket RPC loop to worker threads."""

    def __init__(
        self, initial_raw_obs: Mapping[str, Any], *, task: str = "unknown",
        calibration: str = "constant", frame_sink: Optional[FrameSink] = None,
    ) -> None:
        super().__init__(task=task, calibration=calibration, frame_sink=frame_sink)
        self._cond = threading.Condition()
        self._frame_seq = 0
        self._queued_action: Optional[dict[str, np.ndarray]] = None
        self._dispatched = False
        self._await_seq = 0
        self._worker_done = False
        self._wait_holds = 0
        self._tail_holds = 0
        self._seed_initial_state(initial_raw_obs)

    def hold_until_end(self) -> int:
        """No-op for RPC transport because next_action() emits hold frames directly."""
        return 0

    def evaluation(self) -> dict[str, Any]:
        report = super().evaluation()
        report.update(transport="ws_rpc", keepalive_holds=int(self._wait_holds), post_finish_holds=int(self._tail_holds))
        return report

    def mark_agent_done(self) -> None:
        """Flag worker completion so future polls emit session_done holds."""
        with self._cond:
            self._worker_done = True
            self._cond.notify_all()

    def mark_episode_end(self, reason: str = "episode_ended") -> None:
        """Unblock waiting callers and latch the rollout termination tag."""
        with self._cond:
            self._episode_over = True
            self._end_reason = str(reason)
            self._queued_action = None
            self._cond.notify_all()

    def close(self) -> None:
        self.mark_episode_end("closed")

    def push_obs(self, raw_obs: Mapping[str, Any]) -> _schema.Observation:
        """Ingest a fresh raw observation from the RPC server loop."""
        with self._cond:
            if self._episode_over:
                return self._latest_obs
            self._frame_seq += 1
            self._step_counter += 1
            fresh = self.convert_observation(raw_obs, tick=self._step_counter)
            self._latest_obs = fresh
            self._cond.notify_all()
        self._notify_sink(fresh)
        return fresh

    def _await_pending_event(self, timeout_s: float) -> None:
        cutoff = time.monotonic() + max(0.01, float(timeout_s))
        while self._queued_action is None and not self._worker_done and not self._episode_over:
            left = cutoff - time.monotonic()
            if left <= 0.0:
                return
            self._cond.wait(timeout=left)

    def next_action(self, *, timeout_s: float = 90.0) -> tuple[list[dict[str, np.ndarray]], str]:
        """Return a queued worker command or a hold tick tagged idle_wait/session_done."""
        with self._cond:
            self._await_pending_event(timeout_s)
            if self._queued_action is not None and not self._episode_over:
                cmd = self._queued_action
                self._queued_action = None
                self._dispatched = True
                self._await_seq = self._frame_seq + 1
                return [cmd], "action"
            hold_act = self.locked_hold_action()
            if self._worker_done or self._episode_over:
                self._tail_holds += 1
                return [hold_act], "session_done"
            self._wait_holds += 1
            return [hold_act], "idle_wait"

    def step(self, commands: Mapping[str, _schema.ArmCommand]) -> _schema.StepOutcome:
        """Submit one control tick and block until its matching observation arrives."""
        native_act = self.build_native_action(commands)
        with self._cond:
            if self._episode_over:
                raise RuntimeError("rollout already terminated")
            _store_latched_targets(self.profile.arms, commands, self._jaw_targets, self._latched_q)
            self._queued_action = native_act
            self._dispatched = False
            self._cond.notify_all()
            while not self._episode_over and not (self._dispatched and self._frame_seq >= self._await_seq):
                self._cond.wait()
            obs = self._latest_obs
            if self._episode_over:
                return _schema.StepOutcome(obs, episode_over=True, reason=self._end_reason or "episode_ended")
            self._dispatched = False
            return _schema.StepOutcome(obs)
