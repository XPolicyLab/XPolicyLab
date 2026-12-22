"""Pure WebSocket-backed RoboDojo environment service and Twin-RUA episode supervisor.

Bridges XPolicyLab's observation/action stream to twin_rua's EnvironmentService
and CLI planner without importing Isaac Sim or holding any TASK_ENV reference.
"""

from __future__ import annotations

import atexit
import hashlib
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from twin_rua.artifacts.store import ArtifactStore
from twin_rua.integrations.robodojo.environment.adapter import Adapter
from twin_rua.integrations.robodojo.environment.geometry import CAMERA_ALIASES
from twin_rua.integrations.robodojo.environment.gripper_geometry import X5Gripper
from twin_rua.integrations.robodojo.environment.ik.recovery import pose_errors, x5_physical_joint_limits
from twin_rua.integrations.robodojo.environment.interarm import ArmCollisionModel, InterArm
from twin_rua.integrations.robodojo.environment.kinematics import (
    GRASP_SITE,
    GRASP_SITE_DESCRIPTION,
    GRASP_SITE_URDF,
    NATIVE_FRAME,
    T_NATIVE_FROM_GRASP,
    ArmFK,
    grasp_pose,
    native_opening,
    native_pose,
    physical_opening,
    pose,
    transform,
)
from twin_rua.integrations.robodojo.environment.native_compat import MAX_IK_JOINT_DELTA_RAD
from twin_rua.integrations.robodojo.environment.robot_geometry import load_robot_geometry
from twin_rua.integrations.robodojo.environment.settling import SETTLE_MODES
from twin_rua.integrations.robot_resources import add_robot_resources
from twin_rua.services.environment.contracts import (
    ArmCommand,
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    EpisodeInfo,
    JointTarget,
    Pose,
    PoseCommand,
    RequestRejected,
    StepReceipt,
)
from twin_rua.services.environment.routes import build_router
from twin_rua.services.environment.service import EnvironmentService
from twin_rua.services.environment.snapshots import CameraFrame, CapturedObservation
from twin_rua.services.hosting import HttpServer, create_app

from .tools.download_assets import verify_x5_assets
from .urdf_ik import StaticRobotSpec, UrdfIkSolver

# Audited static rendered camera intrinsics (integer_pixel_centers, 640x480)
# and room-relative head / link6-relative wrist optical extrinsics for RoboDojo arx_x5.
STATIC_INTRINSIC_HEAD = np.array(
    [
        [288.1325423543974, 0.0, 319.5],
        [0.0, 288.1325423543974, 239.5],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

STATIC_INTRINSIC_WRIST = np.array(
    [
        [397.0412803766092, 0.0, 319.5],
        [0.0, 397.04128037660917, 239.5],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

T_ROOM_FROM_HEAD_OPTICAL = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -0.866025372902234, 0.5000000534895436, -0.4099999964237213],
        [0.0, -0.5000000534895436, -0.866025372902234, 1.3079999685287476],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

T_LINK6_FROM_WRIST_OPTICAL = np.array(
    [
        [0.0, -0.500030, 0.866008, 0.084842],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -0.866008, -0.500030, 0.050940],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

DEFAULT_T_ROOM_FROM_ROOT = {
    "left": np.array(
        [
            [-0.00030194002101779915, -0.9999999544161108, 0.0, -0.30000001192092896],
            [0.9999999544161108, -0.00030194002101779915, 0.0, -0.44999998807907104],
            [0.0, 0.0, 1.0, 0.7649999856948853],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    ),
    "right": np.array(
        [
            [-0.00030194002101779915, -0.9999999544161108, 0.0, 0.30000001192092896],
            [0.9999999544161108, -0.00030194002101779915, 0.0, -0.44999998807907104],
            [0.0, 0.0, 1.0, 0.7649999856948853],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    ),
}

X5_ARM_JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
X5_ARM_JOINT_LIMITS = np.array(
    [
        [-10.0, 10.0],
        [-10.0, 10.0],
        [-10.0, 10.0],
        [-10.0, 10.0],
        [-10.0, 10.0],
        [-3.14, 3.14],
    ],
    dtype=np.float64,
)
X5_GRIPPER_SCALE = [-0.01, 0.044]
X5_GRIPPER_FINGER_LIMITS = np.array([[0.0, 0.044], [0.0, 0.044]], dtype=np.float64)

PLANNER_SWITCHES = {
    "RD_SETTLE_MODE": "all",
    "RD_TWIN_RECOVERY": "on",
    "RD_TWIN_EFFECTS": "on",
    "RD_TWIN_GEOMETRY": "on",
    "RD_TOOL_MOVE_HELP": "1",
    "RD_FAST_PREVIEW": "1",
    "RD_TWIN_STALE_POSE": "1",
    "RD_TWIN_ROW_BUDGET": "1",
    "RD_GRIP_REPORT": "1",
    "RD_HELD_CHECK": "1",
    "RD_TWIN_HISTORY": "1",
    "RD_TWIN_COMPACT_BUDGET": "1",
    "RD_TWIN_RELOCATE": "1",
    "RD_TWIN_QUERY_CROPS": "1",
    "RD_TWIN_QUERY_COORDS": "1",
    "RD_CODEX_TRIM": "1",
    "RD_OPERATOR_CHECKPOINT": "1",
    "RD_TWIN_IDENTITY_GUARD": "1",
    "RD_CODEX_RECEIPT_GUARD": "1",
    "RD_ROBOT_VISUAL_MASK": "1",
    "RD_THIN_GRIP_FIX": "1",
    "RD_TWIN_STATIONARY_REANCHOR": "1",
    "RD_CROSS_SNAPSHOT_TRIANGULATE": "1",
    "RD_MAINTAINER_REASONING_EFFORT": "none",
    "RD_EMPTY_GRASP_GUARD": "1",
    "RD_TWIN_TRACKING_FIX": "1",
    "RD_TWIN_TRANSIT_GUARD": "1",
    "RD_TWIN_CONTEXT_GUARD": "1",
    "RD_TWIN_BATCH9_GUARD": "1",
    "RD_TWIN_QUEUE_COALESCE": "1",
    "RD_INTERARM_ESCAPE": "1",
    "RD_BATCH11_RECOVERY": "1",
    "RD_BATCH12_INTERMEDIATE_OFFER_SKIP": "1",
    "RD_BATCH12_SYNC_BYPASS": "1",
    "RD_GRIPPER_EARLY_STOP": "1",
    "RD_SKILL_DEDUP": "1",
    "RD_BATCH15_IK_CACHE": "1",
    "RD_POST_RELEASE_LIFT_GUARD": "1",
    "RD_LIVELOCK_GUARD": "1",
}

_ACTIVE_SESSIONS: set["WsEpisodeSession"] = set()
_ACTIVE_SESSIONS_LOCK = threading.RLock()
_SIGTERM_INSTALLED = False


@atexit.register
def _close_active_sessions() -> None:
    with _ACTIVE_SESSIONS_LOCK:
        sessions = list(_ACTIVE_SESSIONS)
    for session in sessions:
        try:
            session.close()
        except Exception as exc:
            print(f"TwinRUA episode cleanup failed ({type(exc).__name__})", file=sys.stderr)


def install_session_shutdown_hook() -> None:
    global _SIGTERM_INSTALLED
    if _SIGTERM_INSTALLED or threading.current_thread() is not threading.main_thread():
        return
    previous = signal.getsignal(signal.SIGTERM)

    def handle_sigterm(signum, frame):
        _close_active_sessions()
        if callable(previous):
            previous(signum, frame)
        elif previous == signal.SIG_DFL:
            raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handle_sigterm)
    _SIGTERM_INSTALLED = True


def resolve_x5_urdf_path(workspace_root: Path, model_cfg: dict[str, Any]) -> Path:
    """Locate the X5 URDF and verify the matching collision geometry."""
    candidates: list[Path] = []
    cfg_urdf = model_cfg.get("x5_urdf_path") or os.environ.get("TWIN_RUA_X5_URDF")
    if cfg_urdf:
        candidates.append(Path(str(cfg_urdf)).expanduser())
    candidates.append(Path(__file__).resolve().parent / "calibration" / "X5A.urdf")
    candidates.append(workspace_root / "Assets" / "Robots" / "x5" / "X5A.urdf")
    rt_root = os.environ.get("TWIN_RUA_RUNTIME_ROOT")
    if rt_root:
        candidates.append(Path(rt_root).expanduser() / "build" / "Assets" / "Robots" / "x5" / "X5A.urdf")
        candidates.append(Path(rt_root).expanduser() / "build" / "source" / "Assets" / "Robots" / "x5" / "X5A.urdf")
    for path in candidates:
        if path.is_file():
            path = Path(os.path.abspath(path))
            if not (path.parent / "curobo.yml").is_file():
                path = path.resolve()
            if path.name != "X5A.urdf":
                raise ValueError(f"Expected the audited X5A.urdf, got {path}")
            verify_x5_assets(path.parent)
            return path
    checked = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not locate all 13 audited RoboDojo X5 assets (X5A.urdf, curobo.yml, 9 STL meshes, 2 GLB camera meshes) (checked: {checked}). "
        "Run `python policy/TwinRUA/tools/download_assets.py --stage-x5-from <Assets/Robots/x5>` or set TWIN_RUA_X5_URDF."
    )


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class WsDualKinematics:
    """Simulator-free DualKinematics driven solely by URDF and observed arm joints."""

    def __init__(
        self,
        robots: dict[str, StaticRobotSpec],
        roots: dict[str, np.ndarray],
        state_reader,
        obs_reader=None,
        limits: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.robots = robots
        self._roots = {k: np.asarray(v, dtype=np.float64).copy() for k, v in roots.items()}
        self._state_reader = state_reader
        self._obs_reader = obs_reader
        self._limits = {
            arm: (
                np.asarray(limits[arm], dtype=np.float64).copy()
                if limits is not None and arm in limits
                else x5_physical_joint_limits(r.arm_joints_name, X5_ARM_JOINT_LIMITS)
            )
            for arm, r in robots.items()
        }
        self.native_fk = {
            arm: ArmFK(r.urdf_path, r.arm_joints_name, r.base_link, r.ee_link_name)
            for arm, r in robots.items()
        }
        self.fk = {
            arm: ArmFK(r.urdf_path, r.arm_joints_name, r.base_link, GRASP_SITE, extension=GRASP_SITE_URDF)
            for arm, r in robots.items()
        }

    def root(self, arm: str) -> np.ndarray:
        return self._roots[arm].copy()

    def calibrate_roots_from_obs(self, obs_state: dict[str, Any]) -> None:
        for arm in ("left", "right"):
            q_key = f"{arm}_arm_joint_state"
            pose_key = f"{arm}_ee_pose"
            if q_key not in obs_state or pose_key not in obs_state:
                continue
            q = np.asarray(obs_state[q_key], dtype=np.float64).reshape(-1)
            ee = np.asarray(obs_state[pose_key], dtype=np.float64).reshape(-1)
            if q.shape != (6,) or ee.shape != (7,) or not np.isfinite(np.r_[q, ee]).all():
                continue
            q_norm = float(np.linalg.norm(ee[3:]))
            if abs(q_norm - 1.0) > 1e-2:
                continue
            t_room_link6 = transform(ee[:3], ee[3:] / q_norm)
            t_base_link6 = self.native_fk[arm].matrix(q)
            self._roots[arm] = t_room_link6 @ np.linalg.inv(t_base_link6)

    def check(self) -> dict[str, Any]:
        """Compute genuine FK residuals against live observed ee_pose when present, or report unavailable."""
        obs_state = self._obs_reader() if callable(self._obs_reader) else {}
        if not isinstance(obs_state, dict):
            obs_state = {}
        arms_out: dict[str, Any] = {}
        measured_count = 0
        all_passed = True
        for arm in ("left", "right"):
            q_key = f"{arm}_arm_joint_state"
            pose_key = f"{arm}_ee_pose"
            q_raw = obs_state.get(q_key)
            ee_raw = obs_state.get(pose_key)
            if q_raw is None or ee_raw is None:
                arms_out[arm] = {
                    "available": False,
                    "position_error_m": None,
                    "rotation_error_rad": None,
                    "passed": None,
                    "reason": "ee_pose_unavailable",
                }
                continue
            try:
                q = np.asarray(q_raw, dtype=np.float64).reshape(-1)
                ee = np.asarray(ee_raw, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError):
                arms_out[arm] = {
                    "available": False,
                    "position_error_m": None,
                    "rotation_error_rad": None,
                    "passed": None,
                    "reason": "invalid_ee_pose_observation",
                }
                continue
            q_norm = float(np.linalg.norm(ee[3:])) if ee.shape == (7,) else 0.0
            if q.shape != (6,) or ee.shape != (7,) or not np.isfinite(np.r_[q, ee]).all() or abs(q_norm - 1.0) > 1e-2:
                arms_out[arm] = {
                    "available": False,
                    "position_error_m": None,
                    "rotation_error_rad": None,
                    "passed": None,
                    "reason": "invalid_ee_pose_observation",
                }
                continue
            measured_count += 1
            t_obs = transform(ee[:3], ee[3:] / q_norm)
            t_fk = self.root(arm) @ self.native_fk[arm].matrix(q)
            pos_err = float(np.linalg.norm(t_fk[:3, 3] - t_obs[:3, 3]))
            rot_err = float(Rotation.from_matrix(t_fk[:3, :3] @ t_obs[:3, :3].T).magnitude())
            ok = bool(pos_err <= 0.005 and rot_err <= 0.05)
            all_passed = all_passed and ok
            arms_out[arm] = {
                "available": True,
                "position_error_m": round(pos_err, 6),
                "rotation_error_rad": round(rot_err, 6),
                "passed": ok,
            }
        overall_passed = False if (measured_count > 0 and not all_passed) else (True if measured_count == 2 else None)
        return {
            "available": measured_count > 0,
            "arms": arms_out,
            "passed": overall_passed,
            "physical_steps": 0,
        }

    def preview(self, actions) -> dict[str, Any]:
        arr = np.asarray(actions, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 14 or not (1 <= len(arr) <= 50) or not np.isfinite(arr).all():
            raise ValueError("Expected 1..50 dual X5 joint targets of width 14")
        checks = self.check()
        roots = {arm: self.root(arm) for arm in ("left", "right")}
        trajectory = [
            dict(
                index=i,
                **{
                    arm: dict(
                        **pose(roots[arm] @ self.fk[arm].matrix(row[offset : offset + 6])),
                        gripper_closed=bool(row[offset + 6] < 0.5),
                        gripper_opening=float(row[offset + 6]),
                    )
                    for arm, offset in (("left", 0), ("right", 7))
                },
            )
            for i, row in enumerate(arr)
        ]
        return {
            "trajectory": trajectory,
            "measured_fk_check": checks,
            "physical_steps": 0,
            "frame": "environment_origin",
            "control_frames": {arm: GRASP_SITE for arm in self.robots},
            "interpretation": "kinematic_targets_not_object_future",
        }

    def target(self, targets: dict[str, Any], *, joint_holds: dict[str, Any] | None = None) -> dict[str, Any]:
        joint_holds = joint_holds or {}
        if set(targets) & set(joint_holds) or (set(targets) | set(joint_holds)) != {"left", "right"}:
            raise ValueError("Exactly one pose or joint hold is required per arm")
        obs_joints = self._state_reader()
        action: list[float] = []
        diagnostics: dict[str, Any] = {}
        for arm in ("left", "right"):
            if arm in joint_holds:
                hold = joint_holds[arm]
                action.extend([*hold["joints"], hold["gripper"]])
                diagnostics[arm] = {"held_joints": True}
                continue
            target = targets[arm]
            p = np.asarray(target["position"], dtype=np.float64)
            q = np.asarray(target["quaternion_wxyz"], dtype=np.float64)
            if p.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[p, q]).all() or abs(np.linalg.norm(q) - 1.0) > 1e-4:
                raise ValueError("Finite pose and unit wxyz required")
            joints, diagnostics[arm] = self.fk[arm].bounded_target(
                obs_joints[arm], self._limits[arm], self.root(arm), target
            )
            if type(target["gripper_closed"]) is not bool:
                raise ValueError("Explicit boolean gripper required")
            opening = float(target.get("gripper_opening", float(not target["gripper_closed"])))
            if not np.isfinite(opening) or not (0.0 <= opening <= 1.0):
                raise ValueError("Invalid gripper opening")
            action.extend([*joints.tolist(), opening])
        return {"action": action, "diagnostics": diagnostics, "physical_steps": 0}


class WsActionChannel:
    """Thread-safe rendezvous channel between EnvironmentService worker and Model RPCs."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest_obs: dict[str, Any] | None = None
        self._obs_seq = 0
        self._pending_action: dict[str, np.ndarray] | None = None
        self._awaiting_next_obs_seq: int | None = None
        self._finished = False
        self._cancelled = False
        self._failure: BaseException | None = None
        self._steps = 0
        self._submitted_step_seq = 0
        self._dispatched_step_seq = 0

    @property
    def steps(self) -> int:
        with self._cond:
            return self._steps

    @property
    def ended(self) -> bool:
        with self._cond:
            return self._finished or self._cancelled

    def push_obs(self, obs: dict[str, Any]) -> None:
        with self._cond:
            self._latest_obs = obs
            self._obs_seq += 1
            if self._awaiting_next_obs_seq is not None and self._obs_seq >= self._awaiting_next_obs_seq:
                self._awaiting_next_obs_seq = None
            self._cond.notify_all()

    def current_obs(self) -> dict[str, Any]:
        with self._cond:
            if self._latest_obs is None:
                raise RequestRejected("No WebSocket observation received yet")
            return self._latest_obs

    def submit_step_and_wait_obs(self, action: dict[str, np.ndarray], timeout_s: float = 300.0) -> bool:
        """Submit an action and wait for the next observation.

        Returns True when a fresh post-step observation arrives, or False if the
        episode finished or was cancelled before that observation arrived.
        """
        with self._cond:
            if self._cancelled or self._finished:
                raise RequestRejected("WebSocket episode is no longer active")
            target_obs_seq = self._obs_seq + 1
            step_seq = self._submitted_step_seq + 1
            self._submitted_step_seq = step_seq
            self._pending_action = action
            self._awaiting_next_obs_seq = target_obs_seq
            self._cond.notify_all()
            deadline = time.monotonic() + timeout_s
            while (
                not self._cancelled
                and not self._finished
                and self._awaiting_next_obs_seq is not None
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._awaiting_next_obs_seq = None
                    self._pending_action = None
                    raise TimeoutError("Timed out waiting for evaluator next observation after take_action")
                self._cond.wait(timeout=min(remaining, 1.0))
            if self._obs_seq >= target_obs_seq:
                self._steps += 1
                return True
            if self._finished and not self._cancelled and self._failure is None and self._dispatched_step_seq >= step_seq:
                # Action was already dispatched to the evaluator before terminal trial_end/finish.
                self._steps += 1
                return False
            self._pending_action = None
            return False

    def poll_next_action(self, wait_s: float) -> list[dict[str, Any]]:
        """Called by Model.get_action(): returns [action], [{'twin_rua': 'wait'}], or []."""
        with self._cond:
            deadline = time.monotonic() + max(0.05, float(wait_s))
            while (
                self._pending_action is None
                and not self._finished
                and not self._cancelled
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return [{"twin_rua": "wait"}]
                self._cond.wait(timeout=min(remaining, 0.5))
            if self._failure is not None and self._pending_action is None:
                raise RuntimeError(f"TwinRUA planner aborted unexpectedly: {self._failure}") from self._failure
            if self._pending_action is not None:
                act = self._pending_action
                self._pending_action = None
                self._dispatched_step_seq = self._submitted_step_seq
                self._cond.notify_all()
                return [act]
            return []

    def mark_failed(self, exc: BaseException) -> None:
        with self._cond:
            self._failure = exc
            self._finished = True
            self._awaiting_next_obs_seq = None
            self._cond.notify_all()

    def mark_finished(self) -> None:
        with self._cond:
            self._finished = True
            self._awaiting_next_obs_seq = None
            self._cond.notify_all()

    def cancel(self) -> None:
        with self._cond:
            if not self._finished:
                self._cancelled = True
            self._finished = True
            self._pending_action = None
            self._latest_obs = None
            self._awaiting_next_obs_seq = None
            self._cond.notify_all()


class WsRoboDojoAdapter(Adapter):
    """RoboDojo Adapter backed strictly by XPolicyLab WebSocket observations (zero TASK_ENV)."""

    def __init__(
        self,
        channel: WsActionChannel,
        output_dir: Path,
        urdf_path: Path,
        *,
        episode_id: str,
        ik_joint_delta_guard: bool = True,
        default_instruction: str = "",
    ) -> None:
        self._native_call = lambda _env, fn, **_kw: fn(None)
        self._solver_factory = None
        self.env = None
        self.slot = 0
        self.channel = channel
        self._path_cache = {}
        self._path_cache_state = None
        self._phase_retries = {}
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.layout = None
        self.layout_sha256 = "ws_remote_layout"
        self.episode_id = episode_id
        self.ik_joint_delta_guard = ik_joint_delta_guard
        self.default_instruction = str(default_instruction).strip()
        self.depth_enabled = False
        self.calibration_enabled = True
        self.started = self.sealed = self.closed = False
        self.stop_reason = self.finish_request = None
        self.physics_per_tick = 10

        self.robots = {
            name: StaticRobotSpec(
                arm_name=f"{name}_arm",
                robot_name="x5",
                urdf_path=str(urdf_path),
                base_link="base_link",
                ee_link_name=NATIVE_FRAME,
                arm_joints_name=list(X5_ARM_JOINT_NAMES),
                gripper_name=f"{name}_ee",
                gripper_scale=list(X5_GRIPPER_SCALE),
                gripper_move={"base": "joint7", "sign": 1.0, "mimic": ["joint8", 1.0, 0.0]},
                entity_origin_pose=[
                    float(DEFAULT_T_ROOM_FROM_ROOT[name][0, 3]),
                    float(DEFAULT_T_ROOM_FROM_ROOT[name][1, 3]),
                    float(DEFAULT_T_ROOM_FROM_ROOT[name][2, 3]),
                    0.707,
                    0.0,
                    0.0,
                    0.7072135548501014,
                ],
            )
            for name in ("left", "right")
        }
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=name,
                    control_frame=GRASP_SITE,
                    grasp_site_description=GRASP_SITE_DESCRIPTION,
                    rotation_radius_m=float(np.linalg.norm(T_NATIVE_FROM_GRASP[:3, 3])),
                    joint_names=list(X5_ARM_JOINT_NAMES),
                    joint_tracking_tolerance_rad=0.35,
                    control=ArmControlCapabilities(
                        commands=["joints", "pose"],
                        pose_solver="dls",
                        joint_preview=True,
                    ),
                )
                for name in ("left", "right")
            ],
            cameras=[
                CameraDescription(
                    name=name,
                    role="scene" if name == "head" else "wrist",
                    has_depth=False,
                    has_calibration=True,
                )
                for name in CAMERA_ALIASES
            ],
            control_frequency_hz=25,
            max_episode_steps=10000,
            action_binding="robodojo_pi05",
            metadata={
                "ik_joint_delta_guard": ik_joint_delta_guard,
                "layout_sha256": self.layout_sha256,
                "physics_per_tick": self.physics_per_tick,
                "safe_path_preview": True,
                "joint_home": True,
                "workspace_bounds": [[-1.0, -0.8, 0.5], [1.0, 0.8, 1.3]],
            },
        )
        self.fk: WsDualKinematics | None = None
        self.gripper_commands: dict[str, float] = {"left": 1.0, "right": 1.0}
        self.gripper_limits: dict[str, list[float]] = {
            "left": [0.0, 0.044],
            "right": [0.0, 0.044],
        }
        self.ik_solvers: dict[str, UrdfIkSolver] = {}
        os.environ.setdefault("RD_SETTLE_MODE", "all")
        os.environ.setdefault("RD_FAST_PREVIEW", "1")
        os.environ.setdefault("RD_INTERARM_ESCAPE", "1")
        self.settle_mode = os.environ.get("RD_SETTLE_MODE", "all")
        if self.settle_mode not in SETTLE_MODES:
            raise ValueError(f"RD_SETTLE_MODE must be one of {sorted(SETTLE_MODES)}")
        self._last_open_step: dict[str, int] = {}

    @property
    def steps(self) -> int:
        return self.channel.steps

    @property
    def ended(self) -> bool:
        return self.channel.ended

    def _raw_joint_limits(self, arm: str) -> np.ndarray:
        del arm
        return X5_ARM_JOINT_LIMITS.copy()

    def _read_arm_joints(self) -> dict[str, np.ndarray]:
        raw = self.channel.current_obs()
        state = raw["state"]
        return {
            name: np.asarray(state[f"{name}_arm_joint_state"], dtype=np.float64).reshape(6)
            for name in ("left", "right")
        }

    def start(self, *, reset: bool = False) -> EnvironmentState:
        del reset
        if self.started:
            raise RequestRejected("WebSocket episode initialization was already attempted")
        self.started = True
        raw = self.channel.current_obs()
        self.fk = WsDualKinematics(
            self.robots,
            DEFAULT_T_ROOM_FROM_ROOT,
            self._read_arm_joints,
            obs_reader=lambda: self.channel.current_obs().get("state") or {},
            limits={arm: self._joint_limits(arm) for arm in self.robots},
        )
        self.fk.calibrate_roots_from_obs(raw["state"])

        mesh_sets: dict[str, list] = {}
        models: dict[str, dict] = {}
        arms_cal: dict[str, dict] = {}
        collision_models: dict[str, ArmCollisionModel] = {}
        self.gripper_geometry: dict[str, X5Gripper] = {}
        for name, robot in self.robots.items():
            key = str(Path(robot.urdf_path).resolve())
            if key not in models:
                mesh_sets[key] = []
                models[key] = load_robot_geometry(robot.urdf_path, collision_meshes=mesh_sets[key])
            geometry = models[key]
            collision_models[name] = ArmCollisionModel(geometry, robot.arm_joints_name, mesh_sets[key])
            gripper = X5Gripper(
                geometry,
                scale=robot.gripper_scale,
                limits=X5_GRIPPER_FINGER_LIMITS,
                mimic=robot.gripper_move["mimic"],
                sign=robot.gripper_move["sign"],
            )
            self.gripper_geometry[name] = gripper
            model_id = geometry["asset_sha256"]["X5A.urdf"]
            arms_cal[name] = {"model_id": model_id, "hand": gripper.summary}

        self.interarm = InterArm(collision_models)
        self.ik_solvers = {
            name: UrdfIkSolver(
                self.fk.native_fk[name],
                self.fk.root(name),
                self._joint_limits(name),
                collision_models[name],
                urdf_path=Path(self.robots[name].urdf_path),
            )
            for name in ("left", "right")
        }
        self.description.metadata.update(
            {
                "goal_region_search": True,
                "gripper_opening_models": {name: g.model for name, g in self.gripper_geometry.items()},
                "robot_manual": "robodojo/robot-reference.md",
                "artifact_payloads": {
                    "robot_calibration": {
                        "schema_version": 1,
                        "arms": arms_cal,
                        "models": {g["asset_sha256"]["X5A.urdf"]: g for g in models.values()},
                    }
                },
            }
        )
        add_robot_resources(self.description)

        native = raw["state"]
        self.gripper_commands = {
            name: float(np.clip(np.asarray(native[f"{name}_ee_joint_state"], dtype=float).reshape(-1)[0], 0.0, 1.0))
            for name in ("left", "right")
        }
        initial = self.read_state()
        self.initial_joints = {name: tuple(arm.joints) for name, arm in initial.arms.items()}
        return initial

    def _link6_matrix(self, arm: str, obs_state: dict[str, Any], joints: np.ndarray) -> np.ndarray:
        pose_key = f"{arm}_ee_pose"
        if pose_key in obs_state:
            ee = np.asarray(obs_state[pose_key], dtype=np.float64).reshape(-1)
            if ee.shape == (7,) and np.isfinite(ee).all():
                q_norm = float(np.linalg.norm(ee[3:]))
                if abs(q_norm - 1.0) <= 1e-2:
                    return transform(ee[:3], ee[3:] / q_norm)
        assert self.fk is not None
        return self.fk.root(arm) @ self.fk.native_fk[arm].matrix(joints)

    def read_state(self) -> EnvironmentState:
        if not self.started or self.fk is None:
            raise RequestRejected("WebSocket episode has not started")
        raw = self.channel.current_obs()
        native = raw["state"]
        arms: dict[str, ArmState] = {}
        for name, robot in self.robots.items():
            q = np.asarray(native[f"{name}_arm_joint_state"], dtype=np.float64).reshape(6)
            t_link6 = self._link6_matrix(name, native, q)
            q_xyzw = Rotation.from_matrix(t_link6[:3, :3]).as_quat()
            link_pose = np.array(
                [*t_link6[:3, 3], q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]],
                dtype=np.float64,
            )
            applied = float(np.clip(np.asarray(native[f"{name}_ee_joint_state"], dtype=float).reshape(-1)[0], 0.0, 1.0))
            scale_low, scale_high = robot.gripper_scale
            finger_joint_m = float(np.clip(scale_low + applied * (scale_high - scale_low), 0.0, 0.044))
            opening = physical_opening(robot, self.gripper_limits[name], finger_joint_m)
            control = grasp_pose(link_pose)
            gripper = self.gripper_geometry[name]
            target = self.gripper_commands[name]
            # RoboDojo@d419d61 ObsManager.get_obs() reports control_manager.prev_control for
            # {arm}_ee_joint_state (echoed actuator target, never measured PhysX joint7 jaw position).
            arms[name] = ArmState(
                control_pose=Pose(position=control["position"], quaternion=control["quaternion_wxyz"]),
                joints=q.tolist(),
                gripper=opening,
                gripper_command=target,
                metadata={
                    "gripper_opening_m": None,
                    "gripper_opening_measured": False,
                    "gripper_target_opening_m": gripper.target_opening(target),
                    "gripper_applied_command": applied,
                    "gripper_applied_target_opening_m": gripper.target_opening(applied),
                    "T_world_from_root": self.fk.root(name).tolist(),
                },
            )
        return EnvironmentState(
            arms=arms,
            state_version=self.steps,
            native_steps=self.steps,
            ended=self.ended,
            metadata={"instruction": str(raw.get("instruction") or "").strip() or self.default_instruction},
        )

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        """Solve dls via bounded local Jacobian or native via UrdfIkSolver + delta guard."""
        self._active()
        self._complete(command)
        before = self.read_state()
        commands: dict[str, dict[str, Any]] = {}
        arms: dict[str, Any] = {}
        diagnostics: dict[str, Any] = {
            "solver": command.solver,
            "arms": arms,
            "executed_steps": 0,
            "pose_errors": {},
            "stopped": bool(before.ended),
        }
        holds = {name: target for name, target in command.arms.items() if isinstance(target, JointTarget)}
        clamped_holds: dict[str, dict[str, Any]] = {}
        for name, target in holds.items():
            meas = before.arms[name].joints if name in before.arms else None
            self._check_joint_target(name, target, measured=meas)
            dumped = target.model_dump()
            if meas is not None:
                dumped["joints"] = self._clamp_measured_hold(name, dumped["joints"], meas)
            clamped_holds[name] = dumped
        if command.solver == "dls":
            assert self.fk is not None
            targets = {
                name: {
                    "position": list(target.pose.position),
                    "quaternion_wxyz": list(target.pose.quaternion),
                    "gripper_opening": target.gripper,
                    "gripper_closed": target.gripper < 0.5,
                }
                for name, target in command.arms.items()
                if isinstance(target, ArmCommand)
            }
            try:
                solved = self.fk.target(
                    targets,
                    joint_holds=clamped_holds,
                )
            except ValueError as error:
                diagnostics.update(accepted=False, reason="bounded_ik_rejected", message=str(error))
                return StepReceipt(accepted=False, state=before, diagnostics=diagnostics)
            values = solved["action"]
            commands = {
                name: {"joints": values[offset : offset + 6], "gripper": values[offset + 6]}
                for name, offset in (("left", 0), ("right", 7))
            }
            arms.update(solved["diagnostics"])
        else:
            for name, target in command.arms.items():
                if isinstance(target, JointTarget):
                    joints = np.asarray(clamped_holds[name]["joints"], dtype=np.float64)
                    arms[name] = {"held_joints": True}
                    commands[name] = {"joints": joints.tolist(), "gripper": clamped_holds[name]["gripper"]}
                    continue
                current = np.asarray(before.arms[name].joints)
                goal = native_pose(target.pose.position, target.pose.quaternion)
                result = self._solve_ik(name, goal, current)
                arms[name] = {
                    "ik_status": result["status"],
                    "current_joints": current.tolist(),
                    "ik_joint_delta_guard": self.ik_joint_delta_guard,
                    "recovery": result["recovery"],
                }
                if result["status"] != "Success":
                    diagnostics.update(accepted=False, reason=result["reason"], arm=name)
                    return StepReceipt(accepted=False, state=before, diagnostics=diagnostics)
                joints = result["joint_value"]
                delta = joints - current
                exceeded = np.flatnonzero(np.abs(delta) > MAX_IK_JOINT_DELTA_RAD)
                arms[name].update(
                    target_joints=joints.tolist(),
                    joint_delta_rad=delta.tolist(),
                    max_joint_delta_rad=float(np.max(np.abs(delta))),
                    joint_delta_limit_rad=MAX_IK_JOINT_DELTA_RAD,
                    exceeded_joint_indices=exceeded.tolist(),
                )
                if self.ik_joint_delta_guard and exceeded.size:
                    diagnostics.update(accepted=False, reason="joint_jump_rejected", arm=name)
                    return StepReceipt(accepted=False, state=before, diagnostics=diagnostics)
                commands[name] = {"joints": joints.tolist(), "gripper": target.gripper}

        rejection = self._guard_interarm(before, commands)
        if rejection is not None:
            rejection.diagnostics.update(diagnostics)
            return rejection
        advanced = self._step(commands)
        if advanced:
            after = self.read_state()
            for name, target in command.arms.items():
                if isinstance(target, JointTarget):
                    continue
                measured = after.arms[name].control_pose
                position, orientation = pose_errors(
                    transform(measured.position, measured.quaternion),
                    transform(target.pose.position, target.pose.quaternion),
                )
                diagnostics["pose_errors"][name] = {"position_m": position, "orientation_rad": orientation}
        else:
            # Cancellation releases the observation buffer. Only terminal counters can change.
            after = before.model_copy(update={"ended": self.ended, "native_steps": self.steps,
                                              "state_version": self.steps})
            diagnostics["stale_post_step_obs"] = True
        diagnostics.update(
            accepted=True,
            executed_steps=after.native_steps - before.native_steps,
            stopped=bool(after.ended),
            reason=self.stop_reason,
            commanded_joints={name: value["joints"] for name, value in commands.items()},
        )
        return StepReceipt(accepted=True, state=after, diagnostics=diagnostics)

    def _step(self, commands: dict[str, dict[str, Any]]) -> bool:
        action: dict[str, np.ndarray] = {}
        for name, command in commands.items():
            robot = self.robots[name]
            action[f"{name}_arm_joint_state"] = np.asarray(command["joints"], dtype=np.float32).reshape(6)
            action[f"{name}_ee_joint_state"] = np.array(
                [native_opening(robot, self.gripper_limits[name], command["gripper"])],
                dtype=np.float32,
            )
        advanced = self.channel.submit_step_and_wait_obs(action)
        if not advanced:
            return False
        for name, command in commands.items():
            if float(command["gripper"]) > self.gripper_commands[name] + 0.08:
                self._last_open_step[name] = self.steps
        self.gripper_commands = {name: float(command["gripper"]) for name, command in commands.items()}
        return True

    def _camera_calibration(
        self,
        cam_alias: str,
        vision_entry: dict[str, Any],
        obs_state: dict[str, Any],
        image_hw: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        intrinsic = STATIC_INTRINSIC_HEAD.copy() if cam_alias == "head" else STATIC_INTRINSIC_WRIST.copy()
        intrinsic_source = "static_fallback"
        if "intrinsic_matrix" in vision_entry and vision_entry["intrinsic_matrix"] is not None:
            cand_k = np.asarray(vision_entry["intrinsic_matrix"], dtype=np.float64)
            if (
                cand_k.shape == (3, 3)
                and np.isfinite(cand_k).all()
                and cand_k[0, 0] > 0
                and cand_k[1, 1] > 0
                and np.allclose(cand_k[2], [0.0, 0.0, 1.0], atol=1e-3)
            ):
                intrinsic = cand_k.copy()
                intrinsic_source = "ws_observation"

        # Static/FK ROS optical extrinsics are authoritative over raw OpenGL or dummy extrinsics_matrix payloads.
        if cam_alias == "head":
            extrinsic = T_ROOM_FROM_HEAD_OPTICAL.copy()
            extrinsic_source = "static_head_mount"
        else:
            arm = "left" if cam_alias == "left_wrist" else "right"
            q = np.asarray(obs_state[f"{arm}_arm_joint_state"], dtype=np.float64).reshape(6)
            t_link6 = self._link6_matrix(arm, obs_state, q)
            extrinsic = t_link6 @ T_LINK6_FROM_WRIST_OPTICAL
            extrinsic_source = "fk_wrist_mount"

        height, width = image_hw
        cal_meta = {
            "status": "valid",
            "source": f"{intrinsic_source}+{extrinsic_source}",
            "intrinsic_source": intrinsic_source,
            "extrinsic_source": extrinsic_source,
            "pixel_coordinates": "integer_pixel_centers",
            "render_product": f"ws_{cam_alias}",
            "render_resolution": [int(width), int(height)],
            "tiled": False,
        }
        return intrinsic, extrinsic, cal_meta

    def capture(self, cameras: list[str] | None = None, *, high_resolution: bool = False) -> CapturedObservation:
        del high_resolution
        if not self.started:
            raise RequestRejected("WebSocket episode has not started")
        selected = list(CAMERA_ALIASES) if cameras is None else cameras
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= CAMERA_ALIASES.keys():
            raise RequestRejected("cameras must name distinct supported views")
        raw = self.channel.current_obs()
        vision = raw.get("vision") or {}
        state_dict = raw["state"]
        frames: dict[str, CameraFrame] = {}
        for name in selected:
            source = next((alias for alias in CAMERA_ALIASES[name] if alias in vision), None)
            if source is None:
                raise RequestRejected(f"Camera {name!r} is absent from WebSocket observation")
            entry = vision[source]
            # WsModelServer already decoded camera['color'] into an RGB uint8 ndarray.
            rgb = np.asarray(entry["color"], dtype=np.uint8)[..., :3].copy()
            intrinsic, extrinsic, cal_meta = self._camera_calibration(
                name, entry, state_dict, (int(rgb.shape[0]), int(rgb.shape[1]))
            )
            frames[name] = CameraFrame(rgb, None, intrinsic, extrinsic, cal_meta)
        state = self.read_state()
        return CapturedObservation(
            self.episode_id,
            state.state_version,
            time.time(),
            state.model_dump(mode="json"),
            frames,
            terminated=bool(self.ended),
            truncated=False,
        ).freeze()

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        if not self.sealed:
            self.sealed = True
            self.stop_reason = reason
            self.finish_request = {"reason": reason, "status": status}
            self.channel.mark_finished()
        return self.outcome()

    def outcome(self) -> dict[str, Any]:
        complete = self.ended
        return {
            "task_success": None,
            "native_score": None,
            "complete": complete,
            "terminated": complete,
            "truncated": False,
            "steps": self.steps,
            "finish_request": self.finish_request,
            "stop_reason": self.stop_reason,
        }

    def close(self) -> None:
        self.closed = True
        self.channel.cancel()


class WsEpisodeSession:
    """Owns one episode's local EnvironmentService HTTP server and Twin-RUA planner subprocess."""

    def __init__(
        self,
        initial_obs: dict[str, Any],
        model_cfg: dict[str, Any],
        workspace_root: Path,
        episode_dir: Path,
    ) -> None:
        self.model_cfg = dict(model_cfg)
        self.workspace_root = workspace_root
        self.episode_dir = episode_dir.resolve()
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self.env_dir = self.episode_dir / "env"
        self.agent_dir = self.episode_dir / "agent"
        self.env_dir.mkdir(exist_ok=True)
        self.agent_dir.mkdir(exist_ok=True)

        self.channel = WsActionChannel()
        self.channel.push_obs(initial_obs)
        self.adapter: WsRoboDojoAdapter | None = None
        self.service: EnvironmentService | None = None
        self.http_server: HttpServer | None = None
        self._http_thread: threading.Thread | None = None
        self._planner_proc: subprocess.Popen | None = None
        self._planner_log = None
        self._watchdog_thread: threading.Thread | None = None
        self._planner_pgid: int | None = None
        self._closed_session = False
        self.prune_episode_scratch = bool(self.model_cfg.get("prune_episode_scratch", True))
        self._lifecycle_lock = threading.RLock()
        install_session_shutdown_hook()

        try:
            urdf_path = resolve_x5_urdf_path(workspace_root, model_cfg)
            # Use a neutral planner-facing task ID for every episode.
            task_name = "robodojo_episode"
            seed = int(model_cfg.get("seed") or 0)
            self.run_id = f"twin-rua-ws-{int(time.time())}-{secrets.token_hex(4)}"

            short = str(initial_obs.get("instruction") or "").strip()
            extra_info = initial_obs.get("extra_info")
            detailed = ""
            if isinstance(extra_info, dict):
                detailed = str(extra_info.get("detailed_instruction") or "").strip()
            if not short:
                short = detailed or "Complete the manipulation task."
            if not detailed:
                detailed = short
            # Preserve official `short + "\n\n" + detailed` structure expected by official_prompt.verify().
            self.combined_instruction = f"{short}\n\n{detailed}"
            self.instruction_sha256 = hashlib.sha256(self.combined_instruction.encode("utf-8")).hexdigest()

            self.adapter = WsRoboDojoAdapter(
                self.channel,
                self.env_dir,
                urdf_path,
                episode_id=self.run_id,
                default_instruction=short,
            )
            self.adapter.start()
            info = EpisodeInfo(
                episode_id=self.run_id,
                task=task_name,
                environment=self.adapter.description,
                integration="robodojo",
                capabilities=["motion", "capture", "joint_prefix", "preview"],
                metadata={
                    "task_id": task_name,
                    "seed": seed,
                    "instruction_sha256": self.instruction_sha256,
                    "layout": "ws_remote",
                    "layout_sha256": self.adapter.layout_sha256,
                    "instruction": short,
                    "skill_namespace": "robodojo",
                },
            )
            self.service = EnvironmentService(self.adapter, info, ArtifactStore(self.env_dir))
            self.service.initialize()
            self.port = _free_tcp_port()
            self.http_server = HttpServer(create_app(build_router(self.service)), host="127.0.0.1", port=self.port)
            self._http_thread = threading.Thread(target=self.http_server.start, name="twinrua-ws-env", daemon=True)
            self._http_thread.start()
            with self._lifecycle_lock:
                with _ACTIVE_SESSIONS_LOCK:
                    _ACTIVE_SESSIONS.add(self)
                self._start_planner(task_name, seed)
        except BaseException:
            self.close()
            raise

    def _resolve_api_key(self) -> str:
        for var in ("TWIN_RUA_API_KEY", "DEEPSEEK_API_KEY"):
            val = (os.environ.get(var) or "").strip()
            if val:
                return val
        key_file = os.environ.get("TWIN_RUA_API_KEY_FILE")
        if key_file and Path(key_file).expanduser().is_file():
            return Path(key_file).expanduser().read_text(encoding="utf-8").strip()
        raise RuntimeError(
            "No LLM API key provided for TwinRUA simulator evaluation. "
            "Export TWIN_RUA_API_KEY (or DEEPSEEK_API_KEY / TWIN_RUA_API_KEY_FILE) in the policy server environment."
        )

    def _start_planner(self, task_name: str, seed: int) -> None:
        api_key = self._resolve_api_key()
        url = f"http://127.0.0.1:{self.port}"
        sam3_url = self.model_cfg.get("sam3_url") or os.environ.get("TWIN_RUA_SAM_URL")
        llm_model = str(os.environ.get("TWIN_RUA_MODEL") or self.model_cfg.get("llm_model") or "deepseek-flash")
        provider_profile = str(
            os.environ.get("TWIN_RUA_PROVIDER_PROFILE")
            or self.model_cfg.get("provider_profile")
            or "deepseek.chat_completions"
        )
        provider_url = str(
            os.environ.get("TWIN_RUA_PROVIDER_URL")
            or self.model_cfg.get("provider_url")
            or "https://api.deepseek.com"
        )
        reasoning_effort = str(self.model_cfg.get("reasoning_effort") or "max")
        agent_backend = str(self.model_cfg.get("agent_backend") or "codex")
        episode_timeout_s = int(self.model_cfg.get("episode_timeout_s") or 10800)
        save_exchanges = bool(self.model_cfg.get("save_exchanges", True))

        cmd = [
            sys.executable,
            "-B",
            "-m",
            "twin_rua",
            "run",
            "--integration",
            "robodojo",
            "--task",
            task_name,
            "--run-id",
            self.run_id,
            "--instruction",
            self.combined_instruction,
            "--env-url",
            url,
            "--perception",
            str(self.model_cfg.get("perception_mode") or "twin"),
            "--codex-native-tools",
            "robot",
            "--tool-profile",
            "direct",
            "--tool-return-mode",
            "immediate",
            "--no-include-extra-task-requirements",
            "--no-skill-writing",
            "--agent",
            agent_backend,
            "--model",
            llm_model,
            "--reasoning-effort",
            reasoning_effort,
            "--provider-profile",
            provider_profile,
            "--provider-url",
            provider_url,
            "--context-policy",
            "identity",
            "--codex-web-search",
            "disabled",
            "--episode-timeout-s",
            str(episode_timeout_s),
            "--agent-python",
            sys.executable,
            "--output-dir",
            str(self.agent_dir),
        ]
        if sam3_url:
            cmd.extend(["--sam3-url", str(sam3_url)])
        else:
            cmd.append("--no-sam3")
        if not save_exchanges:
            cmd.append("--no-save-exchanges")

        ep_work = self.episode_dir / "work"
        ep_work.mkdir(exist_ok=True)
        ep_home = self.episode_dir / "home"
        xdg_cache = ep_home / ".cache"
        xdg_config = ep_home / ".config"
        xdg_data = ep_home / ".local" / "share"
        for directory in (ep_home, xdg_cache, xdg_config, xdg_data):
            directory.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        # Metrics-only auth requires the separate supervised launcher and disables exchange storage.
        for var in (
            "TWIN_RUA_METRICS_ONLY",
            "TWIN_RUA_SKILLS_DIR",
            "DEEPSEEK_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "TWIN_RUA_API_KEY_FILE",
        ):
            env.pop(var, None)
        env.update(PLANNER_SWITCHES)
        existing_no_proxy = (os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "").strip()
        no_proxy_val = f"127.0.0.1,localhost,{existing_no_proxy}" if existing_no_proxy else "127.0.0.1,localhost"
        env.update(
            {
                "HOME": str(ep_home),
                "TWIN_RUA_MAINTAINER_HOME": str(self.episode_dir / "maintainer-home"),
                "XDG_CACHE_HOME": str(xdg_cache),
                "XDG_CONFIG_HOME": str(xdg_config),
                "XDG_DATA_HOME": str(xdg_data),
                "TWIN_RUA_API_KEY": api_key,
                "TWIN_RUA_ENV_URL": url,
                "TWIN_RUA_OFFICIAL_ONLY": "1",
                "TWIN_RUA_TWIN_AUDIT": "1",
                "TWIN_RUA_TWIN_CALIBRATED_RGB": "1",
                "TWIN_RUA_GUARD_LOG": "1",
                "TWIN_RUA_INSTRUCTION_SHA256": self.instruction_sha256,
                "TWIN_SEED": str(seed),
                "TWIN_LAYOUT_SHA256": self.adapter.layout_sha256,
                "NO_PROXY": no_proxy_val,
                "no_proxy": no_proxy_val,
            }
        )
        log_fh = (self.episode_dir / "agent.log").open("wb")
        self._planner_log = log_fh
        started_monotonic = time.monotonic()
        self._planner_proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            cwd=str(ep_work),
            start_new_session=True,
        )
        proc = self._planner_proc
        # Capture the new session's group before the watchdog can reap its leader.
        if isinstance(proc.pid, int) and proc.pid > 0:
            with suppress(ProcessLookupError):
                pgid = os.getpgid(proc.pid)
                if pgid == proc.pid and pgid != os.getpgrp():
                    self._planner_pgid = pgid

        def watch_planner() -> None:
            rc = proc.wait()
            elapsed = time.monotonic() - started_monotonic
            if self.adapter is not None and self.adapter.stop_reason == "agent_error":
                print("TwinRUA warning: agent_error triggered passive hold. See agent.log.",
                      file=sys.stderr, flush=True)
            is_wall_timeout = (
                episode_timeout_s > 0
                and (
                    rc == 124
                    or (rc in (137, -signal.SIGKILL) and elapsed >= max(0.0, float(episode_timeout_s) - 5.0))
                )
            )
            if is_wall_timeout and self.adapter is not None and not self.adapter.sealed and not self.adapter.closed:
                # Graceful wall-clock timeout: seal and return [] so deploy.py holds validated joints
                # until TASK_ENV.is_episode_end() without crashing the evaluator worker.
                self.adapter.finish("episode_timeout")
                return
            if rc != 0 and self.adapter is not None and not self.adapter.sealed and not self.adapter.closed:
                self.channel.mark_failed(
                    RuntimeError(f"twin-rua planner exited with status {rc} before finish() (see {self.episode_dir / 'agent.log'})")
                )
            else:
                self.channel.mark_finished()

        self._watchdog_thread = threading.Thread(target=watch_planner, name="twinrua-planner-watch", daemon=True)
        self._watchdog_thread.start()

    def push_obs(self, obs: dict[str, Any]) -> None:
        self.channel.push_obs(obs)

    def poll_action(self, wait_s: float) -> list[dict[str, Any]]:
        return self.channel.poll_next_action(wait_s)

    def finish_from_env(self, grace_s: float | None = None) -> None:
        """Signal clean terminal env end, allow the planner a brief flush window, then close."""
        if grace_s is None:
            grace_s = float(self.model_cfg.get("trial_end_grace_s", 15.0))
        adapter, proc = self.adapter, self._planner_proc
        if adapter is not None:
            adapter.finish("native_end")
        if proc is not None and proc.poll() is None and grace_s > 0:
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=grace_s)
        self.close()

    def _stop_planner(self) -> None:
        proc, pgid = self._planner_proc, self._planner_pgid
        if pgid is not None:
            # The leader may already have exited while descendants still own the group.
            with suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGTERM)
                deadline = time.monotonic() + 10
                while (remaining := deadline - time.monotonic()) > 0:
                    proc.poll()
                    os.killpg(pgid, 0)
                    time.sleep(min(0.05, remaining))
                os.killpg(pgid, signal.SIGKILL)
        elif proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if proc.poll() is None:
            proc.wait(timeout=5)
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=5)

    def close(self) -> None:
        with self._lifecycle_lock:
            if self._closed_session:
                return
            self._closed_session = True
            self.channel.cancel()
            try:
                # Always unwind in reverse order, including partial startup failures.
                with ExitStack() as cleanup:
                    if self.service is not None:
                        cleanup.callback(self.service.close)
                    elif self.adapter is not None:
                        cleanup.callback(self.adapter.close)
                    if self._http_thread is not None and self._http_thread.ident is not None:
                        cleanup.callback(self._http_thread.join, timeout=5)
                    if self.http_server is not None:
                        cleanup.callback(self.http_server.request_stop)
                    if self._planner_log is not None:
                        cleanup.callback(self._planner_log.close)
                    if self._planner_proc is not None:
                        self._stop_planner()
                if self.prune_episode_scratch:
                    for directory in (
                        self.episode_dir / "home", self.episode_dir / "maintainer-home", self.episode_dir / "work",
                        self.env_dir / "images", self.env_dir / "artifacts",
                    ):
                        shutil.rmtree(directory, ignore_errors=True)
                    for session_subdir in self.agent_dir.iterdir():
                        if session_subdir.is_dir() and not session_subdir.is_symlink():
                            for name in ("codex_responses", "exchanges", "images", "artifacts", "tool-receipts", "scratch"):
                                shutil.rmtree(session_subdir / name, ignore_errors=True)
            finally:
                self.adapter = None
                self.service = None
                self.http_server = None
                self._http_thread = None
                self._watchdog_thread = None
                self._planner_proc = None
                self._planner_pgid = None
                self._planner_log = None
                with _ACTIVE_SESSIONS_LOCK:
                    _ACTIVE_SESSIONS.discard(self)
