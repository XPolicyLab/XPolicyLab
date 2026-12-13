"""TVWLA-Harness v7.0 — Competition-Compliant Multimodal Dual-Loop RoboDojo Agent.

Preserves all five core TVWLA architectural pillars while scaling to full RoboDojo-Agent
(Generalization, Precision, Long-Horizon, Memory) under 2026-11-14 Agent Track Rules:
  1. Slow-loop multimodal StateGraph (frozen Qwen3.8-Max) + zero-pixel 25 Hz fast loop
  2. Single frozen, task-agnostic system prompt (zero task-name routing, zero hidden thresholds)
  3. Exact official ARX X5A kinematics + calibrated 3-camera geometry + 2-view ray triangulation
  4. Persistent episode-local EpisodeMemory (objects, hidden-state notes, subgoals, RSI reflections)
  5. Frozen 463,634-param Mini-TWM + Residual PPO with canonical 16D ContactObserver
     (exploiting RoboDojo's gripper_eps=0.2 feedback) + confidence/risk/phase gating + cross-arm CBF Diff-IK QP.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tvwla.config import TVWLAConfig, load_config
from tvwla.embodiment.bimanual_harness import BimanualHarness
from tvwla.fast_loop.reflex import TactileReflexEngine
from tvwla.llm.protocol import VLMClientProtocol
from tvwla.llm.qwen_client import QwenMultimodalClient
from tvwla.math_utils.lie import log_so3, slerp_so3
from tvwla.robodojo.contact_observer import ContactObserver
from tvwla.robodojo.kinematics_and_cameras import (
    ARM_BASES,
    CameraModel,
    HOME_Q,
    JOINT_LIMITS_HIGH,
    JOINT_LIMITS_LOW,
    RoboDojoCameraRig,
    TABLE_Z,
    annotate_camera_for_vlm,
    estimate_finger_gap_m,
    fk_x5a_world,
    grasp_tcp_rotation,
    gripper_holding_object,
    triangulate_rays,
)
from tvwla.schemas.ipc import SkillCommand
from tvwla.schemas.robot import ContactMode, RobotFeedback
from tvwla.schemas.state_core import GraspObjectState
from tvwla.tactile.gating import GateMode
from tvwla.tactile.mini_twm import MiniTWM
from tvwla.tactile.residual_ppo import ResidualPPOPolicy

logger = logging.getLogger(__name__)

_DEFAULT_PROMPT_PATH = (
    Path(__file__).resolve().parents[3]
    / "RoboDojo"
    / "repos"
    / "RoboDojo"
    / "XPolicyLab"
    / "policy"
    / "TVWLA_Harness"
    / "prompts"
    / "system_prompt.md"
)

_FALLBACK_SYSTEM_PROMPT = (
    "You are the frozen slow-loop planner of TVWLA-Harness v7.0 controlling dual 6-DoF tabletop arms "
    "from RGB views and proprioception. Return ONLY strict JSON with observation_summary, memory_notes, "
    "rsi_reflection, record_objects, skill, and params."
)


def _min_jerk(frac: float) -> float:
    f = float(np.clip(frac, 0.0, 1.0))
    return 10.0 * f**3 - 15.0 * f**4 + 6.0 * f**5


def _clamp_workspace(p: np.ndarray, min_z: float = TABLE_Z + 0.005) -> np.ndarray:
    out = np.asarray(p, dtype=np.float64).reshape(3).copy()
    out[0] = float(np.clip(out[0], -0.58, 0.58))
    out[1] = float(np.clip(out[1], -0.36, 0.44))
    out[2] = float(np.clip(out[2], min_z, 1.28))
    return out


@dataclass
class MotionSegment:
    """Single atomic motion segment executed at 25 Hz by the zero-pixel fast loop."""

    kind: str  # "cartesian" | "joint" | "hold" | "gripper"
    arm: str   # "left" | "right" | "both"
    phase: str  # "approach" | "descend" | "grasp" | "lift" | "transport" | "place" | "insert" | "retract" | "wait"
    n_ticks: int
    p_target: Optional[np.ndarray] = None
    R_target: Optional[np.ndarray] = None
    q_target_left: Optional[np.ndarray] = None
    q_target_right: Optional[np.ndarray] = None
    grip_left: Optional[float] = None
    grip_right: Optional[float] = None
    enable_residual: bool = False
    allow_abort: bool = True
    # Runtime state initialized on first tick of segment
    tick: int = 0
    p_start: Optional[np.ndarray] = None
    R_start: Optional[np.ndarray] = None
    q_start_left: Optional[np.ndarray] = None
    q_start_right: Optional[np.ndarray] = None
    grip_start_left: Optional[float] = None
    grip_start_right: Optional[float] = None
    q_goal_solved: Optional[np.ndarray] = None


@dataclass
class SkillExecutionState:
    skill_name: str
    arm: str
    params: Dict[str, Any]
    segments: List[MotionSegment]
    seg_idx: int = 0
    aborted: bool = False
    abort_reason: str = ""
    ik_max_err_mm: float = 0.0
    min_cross_arm_mm: float = 999.0
    peak_surprise: float = 0.0
    max_slip_prob: float = 0.0
    max_force_n: float = 0.0
    gate_modes: Dict[str, int] = field(default_factory=dict)
    ticks_executed: int = 0
    pre_grasp_g_obs: Optional[float] = None


@dataclass
class _ArmStateV7:
    q: np.ndarray
    grip_pos: float


@dataclass
class _V7Obs:
    instruction: str
    detailed_instruction: str
    left: _ArmStateV7
    right: _ArmStateV7
    head_rgb: Optional[np.ndarray] = None
    left_wrist_rgb: Optional[np.ndarray] = None
    right_wrist_rgb: Optional[np.ndarray] = None
    vision_meta: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass
class EpisodeSessionV7:
    """Strictly isolated per-episode state (wiped completely on every reset())."""

    step_count: int = 0
    vlm_turn: int = 0
    instruction: str = ""
    detailed_instruction: str = ""
    memory_notes: str = ""
    tracked_objects: Dict[str, np.ndarray] = field(default_factory=dict)
    failed_attempts: List[str] = field(default_factory=list)
    turn_history: List[Dict[str, str]] = field(default_factory=list)
    last_obs: Optional[_V7Obs] = None
    last_verify_report: Dict[str, Any] = field(default_factory=dict)
    active_skill: Optional[SkillExecutionState] = None
    last_cmd_q: Dict[str, np.ndarray] = field(
        default_factory=lambda: {"left": HOME_Q.copy(), "right": HOME_Q.copy()}
    )
    last_cmd_grip: Dict[str, float] = field(default_factory=lambda: {"left": 1.0, "right": 1.0})
    prev_p_nom: Dict[str, Optional[np.ndarray]] = field(default_factory=lambda: {"left": None, "right": None})
    prev_R_nom: Dict[str, Optional[np.ndarray]] = field(default_factory=lambda: {"left": None, "right": None})
    finished: bool = False
    finish_summary: str = ""
    pending_future: Optional[Future] = None
    pending_started_at: float = 0.0
    trace_log: List[Dict[str, Any]] = field(default_factory=list)
    # Cached last fresh-observation reflex correction for intra-chunk ticks
    last_dp_res: Dict[str, np.ndarray] = field(
        default_factory=lambda: {"left": np.zeros(3, dtype=np.float64), "right": np.zeros(3, dtype=np.float64)}
    )
    last_dg_res: Dict[str, float] = field(default_factory=lambda: {"left": 0.0, "right": 0.0})
    last_force_n: Dict[str, float] = field(default_factory=lambda: {"left": 0.0, "right": 0.0})
    contact_observers: Dict[str, ContactObserver] = field(default_factory=dict)


class TVWLAHarnessV7Agent:
    """Competition-ready TVWLA-Harness v7.0 Agent for RoboDojo & XPolicyLab."""

    WAIT_SENTINEL = [{"tvwla_wait": True}]
    FINISH_SENTINEL = [{"tvwla_finish": True}]

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        checkpoint_path: Optional[str | Path] = None,
        system_prompt_path: Optional[str | Path] = None,
        vlm_client: Optional[VLMClientProtocol] = None,
        use_vlm: bool = True,
        non_blocking_wait: bool = True,
        micro_chunk_steps: int = 2,
        max_vlm_turns: int = 32,
        enable_ppo_residual: bool = True,
        residual_pos_scale_m: float = 0.005,
        save_debug_dir: Optional[str | Path] = None,
    ) -> None:
        cfg_file = Path(config_path) if config_path else (Path(__file__).resolve().parents[3] / "configs" / "robodojo_arx_x5.yaml")
        self.cfg: TVWLAConfig = load_config(cfg_file)
        self.cfg.run_mode = "competition"
        self.use_vlm = bool(use_vlm)
        self.non_blocking_wait = bool(non_blocking_wait)
        self.micro_chunk_steps = max(1, int(micro_chunk_steps))
        self.max_vlm_turns = int(max_vlm_turns)
        self.enable_ppo_residual = bool(enable_ppo_residual)
        self.residual_pos_scale_m = float(residual_pos_scale_m)
        self.save_debug_dir = Path(save_debug_dir) if save_debug_dir else None

        # Frozen task-agnostic system prompt
        p_path = Path(system_prompt_path) if system_prompt_path else _DEFAULT_PROMPT_PATH
        if p_path.exists():
            self.system_prompt = p_path.read_text(encoding="utf-8").strip()
            self.system_prompt_path = str(p_path)
        else:
            self.system_prompt = _FALLBACK_SYSTEM_PROMPT
            self.system_prompt_path = "fallback_inline"
        self.system_prompt_sha256 = hashlib.sha256(self.system_prompt.encode("utf-8")).hexdigest()

        # Exact ARX X5A dual-arm kinematics + cross-arm CBF Diff-IK + calibrated 3-camera rig
        self.bimanual = BimanualHarness.from_dual_arm_config(self.cfg)
        self.camera_rig = RoboDojoCameraRig()

        # Frozen 463,634-param Mini-TWM + Residual PPO fast tactile reflex kernel
        self.weight_lock = threading.Lock()
        with torch.random.fork_rng():
            torch.manual_seed(42)
            self.twm = MiniTWM(self.cfg.tactile_world_model)
            self.ppo = ResidualPPOPolicy(self.cfg.residual_ppo)

        self.checkpoint_path: Optional[str] = None
        if checkpoint_path is not None:
            cp = Path(checkpoint_path)
            if not cp.exists():
                raise FileNotFoundError(f"TVWLA frozen checkpoint not found: {cp}")
            blob = torch.load(cp, map_location="cpu", weights_only=False)
            self.twm.load_state_dict(blob["twm"])
            self.ppo.load_state_dict(blob["ppo"])
            self.checkpoint_path = str(cp)

        # Strictly freeze all neural parameters in competition mode
        self.twm.eval()
        self.ppo.eval()
        for p in self.twm.parameters():
            p.requires_grad_(False)
        for p in self.ppo.parameters():
            p.requires_grad_(False)

        self.trainable_param_count = sum(p.numel() for p in self.twm.parameters()) + sum(
            p.numel() for p in self.ppo.parameters()
        )
        self.reflex_left = TactileReflexEngine(self.cfg, self.twm, self.ppo, self.weight_lock)
        self.reflex_right = TactileReflexEngine(self.cfg, self.twm, self.ppo, self.weight_lock)

        # Frozen Qwen3.8-Max multimodal client
        if vlm_client is not None:
            self.vlm: Optional[VLMClientProtocol] = vlm_client
        elif self.use_vlm:
            vlm_model = os.getenv("TVWLA_VLM_MODEL") or getattr(
                self.cfg.orchestrator, "vlm_model", QwenMultimodalClient.DEFAULT_MODEL
            )
            self.vlm = QwenMultimodalClient(
                model=vlm_model,
                temperature=0.0,
                max_tokens=1400,
                max_image_side=640,
                enable_thinking=False,
            )
        else:
            self.vlm = None

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tvwla_vlm")
        self.session: EpisodeSessionV7 = self._new_session()
        self.last_diagnostics: Dict[str, Any] = {}

    def _new_session(self) -> EpisodeSessionV7:
        sess = EpisodeSessionV7()
        sess.contact_observers = {
            "left": ContactObserver(
                gripper_open_m=0.0888,
                has_force_control=False,
                gripper_normalized=True,
                gripper_is_command_only=False,
            ),
            "right": ContactObserver(
                gripper_open_m=0.0888,
                has_force_control=False,
                gripper_normalized=True,
                gripper_is_command_only=False,
            ),
        }
        self.reflex_left.reset()
        self.reflex_right.reset()
        return sess

    def reset(self) -> None:
        """Official XPolicyLab zero-arg reset: guarantees complete episode isolation."""
        if self.session.pending_future is not None and not self.session.pending_future.done():
            self.session.pending_future.cancel()
        self.session = self._new_session()
        self.last_diagnostics = {"reset": True}

    def on_trial_end(self, result: Optional[Dict[str, Any]] = None) -> None:
        """Optional XPolicyLab lifecycle hook; saves non-privileged debug trace if configured."""
        if self.save_debug_dir is not None and self.session.trace_log:
            self.save_debug_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.save_debug_dir / f"episode_trace_{int(time.time())}.json"
            out_path.write_text(
                json.dumps(
                    {
                        "instruction": self.session.instruction,
                        "vlm_turns": self.session.vlm_turn,
                        "step_count": self.session.step_count,
                        "finished": self.session.finished,
                        "finish_summary": self.session.finish_summary,
                        "memory_notes": self.session.memory_notes,
                        "trace": self.session.trace_log,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        self.reset()

    @staticmethod
    def _decode_raw_obs(raw_obs: Dict[str, Any]) -> _V7Obs:
        """Strictly extract public RGB, joint states, gripper readings, and official instructions (strip depth & GT)."""
        inst = str(raw_obs.get("instruction") or "").strip()
        extra = raw_obs.get("extra_info") if isinstance(raw_obs.get("extra_info"), dict) else {}
        det_inst = str(extra.get("detailed_instruction") or raw_obs.get("detailed_instruction") or "").strip()

        state = raw_obs.get("state") if isinstance(raw_obs.get("state"), dict) else {}

        def _arm_state(side: str) -> _ArmStateV7:
            q_raw = state.get(f"{side}_arm_joint_state", raw_obs.get(f"{side}_arm_joint_state", HOME_Q))
            g_raw = state.get(f"{side}_ee_joint_state", raw_obs.get(f"{side}_ee_joint_state", [1.0]))
            q = np.asarray(q_raw, dtype=np.float64).reshape(-1)[:6]
            if q.size < 6:
                q = np.pad(q, (0, 6 - q.size))
            g_arr = np.asarray(g_raw, dtype=np.float64).reshape(-1)
            g = float(np.clip(g_arr[0] if g_arr.size > 0 else 1.0, 0.0, 1.0))
            return _ArmStateV7(q=q, grip_pos=g)

        vision = raw_obs.get("vision") if isinstance(raw_obs.get("vision"), dict) else {}
        cams: Dict[str, Optional[np.ndarray]] = {"cam_head": None, "cam_left_wrist": None, "cam_right_wrist": None}
        meta: Dict[str, Dict[str, Any]] = {}
        for cname in list(cams.keys()):
            entry = vision.get(cname)
            if isinstance(entry, dict) and entry.get("color") is not None:
                arr = np.asarray(entry["color"])
                if arr.ndim == 3 and arr.shape[2] >= 3:
                    rgb = arr[:, :, :3]
                    if rgb.dtype != np.uint8:
                        rgb = np.clip(rgb * (255.0 if rgb.max() <= 1.01 else 1.0), 0, 255).astype(np.uint8)
                    cams[cname] = rgb
                    m: Dict[str, Any] = {"shape": rgb.shape}
                    if entry.get("intrinsic_matrix") is not None:
                        m["intrinsic_matrix"] = np.asarray(entry["intrinsic_matrix"], dtype=np.float64)
                    if entry.get("extrinsic_matrix") is not None:
                        m["extrinsic_matrix"] = np.asarray(entry["extrinsic_matrix"], dtype=np.float64)
                    meta[cname] = m

        return _V7Obs(
            instruction=inst,
            detailed_instruction=det_inst,
            left=_arm_state("left"),
            right=_arm_state("right"),
            head_rgb=cams["cam_head"],
            left_wrist_rgb=cams["cam_left_wrist"],
            right_wrist_rgb=cams["cam_right_wrist"],
            vision_meta=meta,
        )

    def update_obs(self, raw_obs: Dict[str, Any]) -> None:
        """Decode official RoboDojo observation dict (stripping depth and any oracle objects)."""
        norm = self._decode_raw_obs(raw_obs)
        sess = self.session
        sess.last_obs = norm
        if norm.instruction and not sess.instruction:
            sess.instruction = norm.instruction
        if norm.detailed_instruction and not sess.detailed_instruction:
            sess.detailed_instruction = norm.detailed_instruction
        if sess.step_count == 0:
            sess.last_cmd_q["left"] = norm.left.q.copy()
            sess.last_cmd_q["right"] = norm.right.q.copy()
            sess.last_cmd_grip["left"] = float(np.clip(norm.left.grip_pos, 0.0, 1.0))
            sess.last_cmd_grip["right"] = float(np.clip(norm.right.grip_pos, 0.0, 1.0))

    def update_obs_batch(self, obs_list: Sequence[Dict[str, Any]]) -> None:
        if len(obs_list) != 1:
            raise ValueError("TVWLA_Harness runs with eval_batch=false (1 environment per server).")
        self.update_obs(obs_list[0])

    # ------------------------------------------------------------------
    # Fast-Loop 25 Hz Execution Engine (Zero-Pixel)
    # ------------------------------------------------------------------
    def _build_action_dict(self, q_l: np.ndarray, g_l: float, q_r: np.ndarray, g_r: float) -> Dict[str, np.ndarray]:
        ql = np.clip(np.asarray(q_l, dtype=np.float32).reshape(6), JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH).astype(np.float32)
        qr = np.clip(np.asarray(q_r, dtype=np.float32).reshape(6), JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH).astype(np.float32)
        return {
            "left_arm_joint_state": ql,
            "left_ee_joint_state": np.array([float(np.clip(g_l, 0.0, 1.0))], dtype=np.float32),
            "right_arm_joint_state": qr,
            "right_ee_joint_state": np.array([float(np.clip(g_r, 0.0, 1.0))], dtype=np.float32),
        }

    def _hold_action(self) -> Dict[str, np.ndarray]:
        obs = self.session.last_obs
        if obs is None:
            return self._build_action_dict(HOME_Q, 1.0, HOME_Q, 1.0)
        return self._build_action_dict(
            obs.left.q,
            self.session.last_cmd_grip["left"],
            obs.right.q,
            self.session.last_cmd_grip["right"],
        )

    @staticmethod
    def _geodesic_tilt_rotation(R_base: np.ndarray, pitch_deg: float, rad_yaw_deg: float) -> np.ndarray:
        """Minimally rotate R_base so its approach axis (-z_tcp) tilts to (pitch_deg, rad_yaw_deg) with ZERO roll flip."""
        p = math.radians(float(pitch_deg))
        y = math.radians(float(rad_yaw_deg))
        a_cur = -R_base[:, 2]
        a_des = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)], dtype=np.float64)
        a_des /= max(float(np.linalg.norm(a_des)), 1e-9)
        v = np.cross(a_cur, a_des)
        s = float(np.linalg.norm(v))
        c = float(np.clip(np.dot(a_cur, a_des), -1.0, 1.0))
        if s < 1e-8:
            return R_base.copy()
        k = v / s
        K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
        R_tilt = np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)
        return R_tilt @ R_base

    def _select_reachable_rotation(
        self,
        arm: str,
        p_check: np.ndarray,
        pitch_deg: float,
        yaw_deg: float,
        roll_deg: float,
        q_left_cur: np.ndarray,
        q_right_cur: np.ndarray,
        p_aux: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """Return requested TCP rotation if reachable (<8mm IK err at both p_check and p_aux),
        else smoothly tilt radially away from the shoulder via minimal SO(3) geodesic rotation (zero wrist twist!).
        """
        R_req = grasp_tcp_rotation(pitch_deg=pitch_deg, yaw_deg=yaw_deg, roll_deg=roll_deg)
        neutral = np.array([0.0, 0.75, 1.15, -0.45, 0.0, 0.0], dtype=np.float64)
        ql_s = neutral if arm == "left" else q_left_cur
        qr_s = neutral if arm == "right" else q_right_cur
        pts = [p_check] + ([p_aux] if p_aux is not None else [])

        def _eval_rot(R_try: np.ndarray) -> float:
            worst = 0.0
            for pt in pts:
                sc = self.bimanual.solve_ik_pose(
                    arm=arm,  # type: ignore[arg-type]
                    p_des=pt,
                    R_des=R_try,
                    q_left_init=ql_s,
                    q_right_init=qr_s,
                    max_iters=75,
                    pos_tol_m=0.002,
                )
                err = sc.pos_err_m if sc.collision_free else 1.0
                worst = max(worst, err)
            return worst

        best_R = R_req
        best_err = _eval_rot(R_req)
        if best_err <= 0.008:
            return best_R, best_err

        # Minimal geodesic radial tilts (preserves jaw roll continuity — only ~18 deg gentle tilt!)
        base_pos, _ = ARM_BASES[arm]
        rad_yaw = math.degrees(math.atan2(float(p_check[1] - base_pos[1]), float(p_check[0] - base_pos[0])))
        for p_cand in (72.0, 58.0, 45.0, 35.0):
            if p_cand >= pitch_deg - 3.0:
                continue
            R_cand = self._geodesic_tilt_rotation(R_req, p_cand, rad_yaw)
            err = _eval_rot(R_cand)
            if err < best_err:
                best_err = err
                best_R = R_cand
            if best_err <= 0.006:
                break
        return best_R, best_err

    def _step_active_skill_tick(self, fresh_obs: bool = True) -> Tuple[Dict[str, np.ndarray], bool]:
        """Advance the active skill by 1 control tick (0.04 s) with closed-loop Mini-TWM + PPO + CBF Diff-IK."""
        sess = self.session
        sk = sess.active_skill
        obs = sess.last_obs
        assert sk is not None and obs is not None

        if sk.seg_idx >= len(sk.segments):
            return self._hold_action(), True

        seg = sk.segments[sk.seg_idx]
        q_l_meas = obs.left.q.copy()
        q_r_meas = obs.right.q.copy()
        g_l_obs = float(np.clip(obs.left.grip_pos, 0.0, 1.0))
        g_r_obs = float(np.clip(obs.right.grip_pos, 0.0, 1.0))

        # Initialize segment start poses on tick 0
        if seg.tick == 0:
            seg.q_start_left = sess.last_cmd_q["left"].copy()
            seg.q_start_right = sess.last_cmd_q["right"].copy()
            seg.grip_start_left = float(sess.last_cmd_grip["left"])
            seg.grip_start_right = float(sess.last_cmd_grip["right"])
            if seg.arm in ("left", "right"):
                fk_s = fk_x5a_world(seg.arm, seg.q_start_left if seg.arm == "left" else seg.q_start_right)["tcp"]
                seg.p_start = fk_s[:3, 3].copy()
                seg.R_start = fk_s[:3, :3].copy()
                if seg.kind == "cartesian" and seg.p_target is not None and seg.R_target is not None:
                    # Solve collision-free endpoint IK once; if starting near singularity (HOME_Q), use smooth joint-space interpolation!
                    ql_i = seg.q_start_left.copy()
                    qr_i = seg.q_start_right.copy()
                    sol = self.bimanual.solve_ik_pose(
                        arm=seg.arm,  # type: ignore[arg-type]
                        p_des=seg.p_target,
                        R_des=seg.R_target,
                        q_left_init=ql_i,
                        q_right_init=qr_i,
                        max_iters=90,
                        pos_tol_m=0.002,
                    )
                    if sol.collision_free and sol.pos_err_m < 0.035:
                        seg.q_goal_solved = sol.q.copy()
                        sk.ik_max_err_mm = max(sk.ik_max_err_mm, sol.pos_err_m * 1000.0)
                    else:
                        # Retry with an elevated neutral seed if starting near flat HOME_Q singularity
                        neutral_seed = np.array([0.0, 0.75, 1.15, -0.45, 0.0, 0.0], dtype=np.float64)
                        ql_n = neutral_seed if seg.arm == "left" else ql_i
                        qr_n = neutral_seed if seg.arm == "right" else qr_i
                        sol2 = self.bimanual.solve_ik_pose(
                            arm=seg.arm,  # type: ignore[arg-type]
                            p_des=seg.p_target,
                            R_des=seg.R_target,
                            q_left_init=ql_n,
                            q_right_init=qr_n,
                            max_iters=90,
                            pos_tol_m=0.002,
                        )
                        if sol2.collision_free and sol2.pos_err_m < 0.045:
                            seg.q_goal_solved = sol2.q.copy()
                            sk.ik_max_err_mm = max(sk.ik_max_err_mm, sol2.pos_err_m * 1000.0)
            if seg.phase == "grasp":
                sk.pre_grasp_g_obs = g_l_obs if seg.arm == "left" else g_r_obs

        frac = _min_jerk(float(seg.tick + 1) / float(max(seg.n_ticks, 1)))
        q_l_cmd = sess.last_cmd_q["left"].copy()
        q_r_cmd = sess.last_cmd_q["right"].copy()
        g_l_cmd = sess.last_cmd_grip["left"] if seg.grip_left is None else float(seg.grip_left)
        g_r_cmd = sess.last_cmd_grip["right"] if seg.grip_right is None else float(seg.grip_right)

        if seg.kind == "hold":
            # Hold strictly motionless (critical for observation-first memory scenes)
            q_l_cmd = q_l_meas.copy()
            q_r_cmd = q_r_meas.copy()
        elif seg.kind == "gripper":
            # Smoothly ramp gripper opening/closing over first 65% of ticks (prevents violent jaw slam / object launch!)
            q_l_cmd = sess.last_cmd_q["left"].copy()
            q_r_cmd = sess.last_cmd_q["right"].copy()
            g_ramp = float(np.clip((seg.tick + 1) / max(1.0, 0.65 * seg.n_ticks), 0.0, 1.0))
            if seg.grip_left is not None and seg.grip_start_left is not None:
                g_l_cmd = (1.0 - g_ramp) * seg.grip_start_left + g_ramp * float(seg.grip_left)
            if seg.grip_right is not None and seg.grip_start_right is not None:
                g_r_cmd = (1.0 - g_ramp) * seg.grip_start_right + g_ramp * float(seg.grip_right)
        elif seg.kind == "joint":
            assert seg.q_start_left is not None and seg.q_start_right is not None
            if seg.q_target_left is not None:
                q_l_cmd = (1.0 - frac) * seg.q_start_left + frac * seg.q_target_left
            if seg.q_target_right is not None:
                q_r_cmd = (1.0 - frac) * seg.q_start_right + frac * seg.q_target_right
        elif seg.kind == "cartesian" and seg.arm in ("left", "right"):
            arm = seg.arm
            assert seg.p_start is not None and seg.R_start is not None
            assert seg.p_target is not None and seg.R_target is not None
            p_nom = (1.0 - frac) * seg.p_start + frac * seg.p_target
            R_nom = slerp_so3(seg.R_start, seg.R_target, frac)

            q_cur_arm = q_l_meas if arm == "left" else q_r_meas
            g_obs_arm = g_l_obs if arm == "left" else g_r_obs
            g_tgt_arm = g_l_cmd if arm == "left" else g_r_cmd
            fk_cur = fk_x5a_world(arm, q_cur_arm)["tcp"]
            p_tcp_meas, R_tcp_meas = fk_cur[:3, 3], fk_cur[:3, :3]

            # Update ContactObserver + Mini-TWM + Residual PPO ONLY on genuine fresh observations
            # outside free-air HOME_Q lift-off transit (eliminates all stale-obs & transit spikes!)
            q_start_arm_chk = seg.q_start_left if arm == "left" else seg.q_start_right
            in_free_home_transit = (
                seg.phase in ("approach", "transit")
                and seg.q_goal_solved is not None
                and q_start_arm_chk is not None
                and float(np.linalg.norm(q_start_arm_chk - HOME_Q)) < 0.35
            )
            if fresh_obs and not in_free_home_transit:
                p_prev_cmd = fk_x5a_world(arm, sess.last_cmd_q[arm])["tcp"][:3, 3]
                c_obs = sess.contact_observers[arm].observe(
                    q=q_cur_arm,
                    q_target=sess.last_cmd_q[arm],
                    grip_pos=g_obs_arm,
                    grip_target=g_tgt_arm,
                    p_tcp=p_tcp_meas,
                    p_target=p_prev_cmd,
                    dt_s=0.04 * max(1, self.micro_chunk_steps),
                )
                desc = c_obs.descriptor
                sess.last_force_n[arm] = float(desc.normal_force_total)
                sk.max_force_n = max(sk.max_force_n, float(desc.normal_force_total))

                p_prev = sess.prev_p_nom[arm] if sess.prev_p_nom[arm] is not None else p_nom
                R_prev = sess.prev_R_nom[arm] if sess.prev_R_nom[arm] is not None else R_nom
                nom_delta = np.concatenate([p_nom - p_prev, log_so3(R_nom @ R_prev.T)]).astype(np.float32)
                sess.prev_p_nom[arm] = p_nom.copy()
                sess.prev_R_nom[arm] = R_nom.copy()

                reflex = self.reflex_left if arm == "left" else self.reflex_right
                o_compact = np.array([0.04, 0.04, 0.04, 0.6], dtype=np.float32)
                dummy_cmd = SkillCommand(
                    cmd_id=f"{sk.skill_name}_{seg.phase}",
                    skill_name=sk.skill_name,
                    waypoints=[],
                    o_grasp_compact=o_compact,
                    target_obj_pos=seg.p_target.copy(),
                    enable_ppo_residual=bool(self.enable_ppo_residual and seg.enable_residual),
                    action_mask=ContactObserver.DEFAULT_MASK_NO_FORCE.copy(),
                )
                fb = RobotFeedback(
                    timestamp_s=sess.step_count * 0.04,
                    q=q_cur_arm,
                    dq=np.zeros(6, dtype=np.float64),
                    tau=np.zeros(6, dtype=np.float64),
                    grip_pos=g_obs_arm,
                    grip_vel=0.0,
                    tactile=desc,
                    estop=False,
                    object_lifted=bool(seg.phase in ("lift", "transport")),
                    object_height_m=max(0.0, float(p_tcp_meas[2] - TABLE_Z)),
                )
                phase_enc = np.array([float(sk.seg_idx) / max(len(sk.segments), 1), frac], dtype=np.float32)
                snap = reflex.step(
                    cmd=dummy_cmd,
                    p_tcp=p_tcp_meas,
                    R_tcp=R_tcp_meas,
                    fb=fb,
                    desc=desc,
                    nom_delta=nom_delta,
                    phase_encoding=phase_enc,
                    explore_ppo=False,
                    phase=seg.phase,
                )
                sk.peak_surprise = max(sk.peak_surprise, float(snap.surprise))
                sk.max_slip_prob = max(sk.max_slip_prob, float(snap.slip_prob))
                sk.gate_modes[snap.gate_mode] = sk.gate_modes.get(snap.gate_mode, 0) + 1

                # GateMode.ABORT preemption -> safe +5 cm retract & hand control back to slow loop RSI
                if seg.allow_abort and snap.gate_mode == GateMode.ABORT.value:
                    sk.aborted = True
                    sk.abort_reason = (
                        f"Tactile GateMode.ABORT in {seg.phase} "
                        f"(force={desc.normal_force_total:.1f}N, surprise={snap.surprise:.2f}, slip={snap.slip_prob:.2f})"
                    )
                    p_safe = _clamp_workspace(p_tcp_meas + np.array([0.0, 0.0, 0.05]))
                    sk.segments = [
                        MotionSegment(
                            kind="cartesian",
                            arm=arm,
                            phase="retract",
                            n_ticks=12,
                            p_target=p_safe,
                            R_target=R_tcp_meas.copy(),
                            grip_left=g_l_cmd,
                            grip_right=g_r_cmd,
                            enable_residual=False,
                            allow_abort=False,
                        )
                    ]
                    sk.seg_idx = 0
                    return self._hold_action(), False

                if self.enable_ppo_residual and seg.enable_residual:
                    sess.last_dp_res[arm] = np.clip(
                        snap.gate_scale * snap.delta_a[:3] * self.residual_pos_scale_m,
                        -0.006,
                        0.006,
                    )
                    # While holding an object (g_tgt < 0.2), residual may only tighten grip, NEVER loosen!
                    raw_dg = float(snap.gate_scale * snap.delta_a[6] * 0.03)
                    sess.last_dg_res[arm] = min(0.0, raw_dg) if g_tgt_arm < 0.2 else 0.0
                else:
                    sess.last_dp_res[arm] = np.zeros(3, dtype=np.float64)
                    sess.last_dg_res[arm] = 0.0

            # Fuse bounded Residual PPO displacement when active
            if self.enable_ppo_residual and seg.enable_residual:
                p_ref = _clamp_workspace(p_nom + sess.last_dp_res[arm], min_z=TABLE_Z + 0.005)
                if arm == "left":
                    g_l_cmd = float(np.clip(g_l_cmd + sess.last_dg_res[arm], 0.0, 1.0))
                else:
                    g_r_cmd = float(np.clip(g_r_cmd + sess.last_dg_res[arm], 0.0, 1.0))
            else:
                p_ref = _clamp_workspace(p_nom, min_z=TABLE_Z + 0.005)

            # Singularity-safe tracking: if arm starts near flat HOME_Q and has a solved goal, blend cleanly in joint space;
            # otherwise solve tight Cartesian IK / CBF Diff-IK QP with gentle holding-phase rate limit!
            q_start_arm = seg.q_start_left if arm == "left" else seg.q_start_right
            assert q_start_arm is not None
            near_home_transit = (
                seg.phase in ("approach", "transit")
                and seg.q_goal_solved is not None
                and float(np.linalg.norm(q_start_arm - HOME_Q)) < 0.35
            )
            if near_home_transit and seg.q_goal_solved is not None:
                q_next = (1.0 - frac) * q_start_arm + frac * seg.q_goal_solved
                ql_try = q_next if arm == "left" else q_l_cmd
                qr_try = q_next if arm == "right" else q_r_cmd
                clr, _ = self.bimanual.min_cross_arm_clearance(ql_try, qr_try)
                sk.min_cross_arm_mm = min(sk.min_cross_arm_mm, float(clr) * 1000.0)
                if float(clr) >= 0.015:
                    if arm == "left":
                        q_l_cmd = q_next
                    else:
                        q_r_cmd = q_next
            else:
                q_seed = sess.last_cmd_q[arm]
                ql_s = q_seed if arm == "left" else q_l_meas
                qr_s = q_seed if arm == "right" else q_r_meas
                sol_step = self.bimanual.solve_ik_pose(
                    arm=arm,  # type: ignore[arg-type]
                    p_des=p_ref,
                    R_des=R_nom,
                    q_left_init=ql_s,
                    q_right_init=qr_s,
                    max_iters=35,
                    pos_tol_m=0.0012,
                )
                dq_lim = 0.095 if (g_tgt_arm < 0.25 or seg.phase in ("lift", "transport", "place", "insert")) else 0.16
                if sol_step.collision_free and sol_step.pos_err_m < 0.025:
                    dq = np.clip(sol_step.q - q_seed, -dq_lim, dq_lim)
                    q_next = q_seed + dq
                    sk.ik_max_err_mm = max(sk.ik_max_err_mm, sol_step.pos_err_m * 1000.0)
                    sk.min_cross_arm_mm = min(sk.min_cross_arm_mm, sol_step.cross_arm_clearance_m * 1000.0)
                    if arm == "left":
                        q_l_cmd = q_next
                    else:
                        q_r_cmd = q_next
                else:
                    out = self.bimanual.step_diff_ik(
                        arm=arm,  # type: ignore[arg-type]
                        p_des=p_ref,
                        R_des=R_nom,
                        grip_des=g_tgt_arm,
                        q_left=q_l_meas,
                        q_right=q_r_meas,
                        dt_rt=0.04,
                        normal_force_n=sess.last_force_n[arm],
                    )
                    if out.ok:
                        q_next = q_seed + np.clip(out.q_des - q_seed, -dq_lim, dq_lim)
                        if arm == "left":
                            q_l_cmd = q_next
                        else:
                            q_r_cmd = q_next

        # Cross-arm safety check on every single tick
        clr_now, _ = self.bimanual.min_cross_arm_clearance(q_l_cmd, q_r_cmd)
        sk.min_cross_arm_mm = min(sk.min_cross_arm_mm, float(clr_now) * 1000.0)

        sess.last_cmd_q["left"] = q_l_cmd.copy()
        sess.last_cmd_q["right"] = q_r_cmd.copy()
        sess.last_cmd_grip["left"] = g_l_cmd
        sess.last_cmd_grip["right"] = g_r_cmd

        seg.tick += 1
        sk.ticks_executed += 1
        sess.step_count += 1

        if seg.tick >= seg.n_ticks:
            # Closed-loop arrival settling on critical precision segments before grasping/releasing:
            # wait up to 8 extra ticks until physical measured TCP settles within 5 mm of p_target!
            settled = True
            if (
                seg.kind == "cartesian"
                and seg.arm in ("left", "right")
                and seg.p_target is not None
                and seg.phase in ("descend", "place", "insert")
                and seg.tick < seg.n_ticks + 8
            ):
                q_m = q_l_meas if seg.arm == "left" else q_r_meas
                p_m = fk_x5a_world(seg.arm, q_m)["tcp"][:3, 3]
                if float(np.linalg.norm(p_m - seg.p_target)) > 0.005:
                    settled = False
            if settled:
                sk.seg_idx += 1
                # If a pick finished its lift with EMPTY jaws, physically re-open the gripper cleanly (6 ticks)
                # so the VLM immediately sees open jaws and never wastes a turn calling set_gripper(1.0)!
                if (
                    sk.skill_name == "pick"
                    and seg.phase == "lift"
                    and sk.seg_idx >= len(sk.segments)
                    and seg.arm in ("left", "right")
                ):
                    g_chk = g_l_obs if seg.arm == "left" else g_r_obs
                    c_chk = g_l_cmd if seg.arm == "left" else g_r_cmd
                    is_hold, _ = gripper_holding_object(g_chk, c_chk)
                    if not is_hold:
                        sk.segments.append(
                            MotionSegment(
                                kind="gripper",
                                arm=seg.arm,
                                phase="retract",
                                n_ticks=10,
                                grip_left=(1.0 if seg.arm == "left" else None),
                                grip_right=(1.0 if seg.arm == "right" else None),
                                enable_residual=False,
                                allow_abort=False,
                            )
                        )

        done = sk.seg_idx >= len(sk.segments)
        return self._build_action_dict(q_l_cmd, g_l_cmd, q_r_cmd, g_r_cmd), done

    def _finalize_skill_verify(self) -> None:
        """Compute physical VerifyEffect summary when a skill completes or aborts."""
        sess = self.session
        sk = sess.active_skill
        obs = sess.last_obs
        if sk is None or obs is None:
            return
        arm = sk.arm if sk.arm in ("left", "right") else "left"
        g_l = float(np.clip(obs.left.grip_pos, 0.0, 1.0))
        g_r = float(np.clip(obs.right.grip_pos, 0.0, 1.0))
        hold_l, gap_l = gripper_holding_object(g_l, sess.last_cmd_grip["left"])
        hold_r, gap_r = gripper_holding_object(g_r, sess.last_cmd_grip["right"])

        verify: Dict[str, Any] = {
            "skill": sk.skill_name,
            "arm": sk.arm,
            "ticks": sk.ticks_executed,
            "aborted": sk.aborted,
            "abort_reason": sk.abort_reason,
            "ik_max_err_mm": round(sk.ik_max_err_mm, 2),
            "min_cross_arm_mm": round(sk.min_cross_arm_mm if sk.min_cross_arm_mm < 900 else 300.0, 1),
            "tactile_peak_surprise": round(sk.peak_surprise, 3),
            "tactile_max_slip_prob": round(sk.max_slip_prob, 3),
            "tactile_max_force_N": round(sk.max_force_n, 2),
            "gate_modes": dict(sk.gate_modes),
            "left_holding": hold_l,
            "left_gap_mm": round(gap_l * 1000.0, 1),
            "right_holding": hold_r,
            "right_gap_mm": round(gap_r * 1000.0, 1),
        }
        if sk.skill_name == "pick":
            picked_ok = hold_l if arm == "left" else hold_r
            verify["grasp_verified"] = picked_ok
            if not picked_ok:
                # Immediately command gripper back open so next turn never wastes a set_gripper call
                sess.last_cmd_grip[arm] = 1.0
                msg = f"pick({arm}, params={sk.params}) reported EMPTY jaws after lift (gap={(gap_l if arm=='left' else gap_r)*1000:.1f}mm)"
                sess.failed_attempts.append(msg)
        if isinstance(sk.params.get("resolved"), list):
            verify["resolved_target_xyz"] = sk.params["resolved"]
        if sk.aborted:
            sess.failed_attempts.append(sk.abort_reason)

        sess.last_verify_report = verify
        sess.active_skill = None

    # ------------------------------------------------------------------
    # Slow-Loop Multimodal VLM Planner & Skill Compiler
    # ------------------------------------------------------------------
    def _resolve_target_xyz(
        self,
        params: Dict[str, Any],
        cams: Dict[str, CameraModel],
        uv_key: str = "head_uv",
        xyz_key: str = "target_xyz",
        default_z: float = TABLE_Z + 0.022,
    ) -> Optional[Tuple[np.ndarray, str]]:
        """Resolve 3D world point from (1) multi-view triangulation, (2) explicit xyz, (3) head_uv back-projection, or (4) memory."""
        z_m = float(params.get("z_m", default_z))

        # 1. Multi-view ray triangulation if >= 2 camera pixels supplied
        rays: List[Tuple[np.ndarray, np.ndarray]] = []
        used_cams: List[str] = []
        for k, cname in ((uv_key, "cam_head"), ("left_wrist_uv", "cam_left_wrist"), ("right_wrist_uv", "cam_right_wrist")):
            uv = params.get(k)
            if isinstance(uv, (list, tuple)) and len(uv) == 2 and cname in cams:
                rays.append(cams[cname].pixel_ray_world(float(uv[0]), float(uv[1])))
                used_cams.append(cname)
        if len(rays) >= 2:
            tri = triangulate_rays(rays)
            if tri.valid:
                return _clamp_workspace(tri.point_world), (
                    f"triangulated({','.join(used_cams)}, res={tri.residual_m*1000:.1f}mm, ang={tri.parallax_deg:.1f}deg)"
                )

        # 2. Explicit world XYZ
        xyz = params.get(xyz_key)
        if isinstance(xyz, (list, tuple)) and len(xyz) == 3:
            return _clamp_workspace(np.asarray(xyz, dtype=np.float64)), "explicit_xyz"

        # 3. Single-view head_uv ray-plane intersection at z_m
        h_uv = params.get(uv_key)
        if isinstance(h_uv, (list, tuple)) and len(h_uv) == 2 and "cam_head" in cams:
            pt = cams["cam_head"].backproject_to_plane(float(h_uv[0]), float(h_uv[1]), z_plane=z_m)
            if pt is not None:
                return _clamp_workspace(pt), f"head_backproj(uv={[round(float(h_uv[0]),1), round(float(h_uv[1]),1)]}, z={z_m:.3f})"

        # 4. Stored EpisodeMemory object_id
        oid = params.get("object_id")
        if isinstance(oid, str) and oid in self.session.tracked_objects:
            return _clamp_workspace(self.session.tracked_objects[oid]), f"memory({oid})"

        return None

    def _compile_skill(self, decision: Dict[str, Any], cams: Dict[str, CameraModel]) -> Optional[SkillExecutionState]:
        sess = self.session
        obs = sess.last_obs
        assert obs is not None

        # Update persistent EpisodeMemory notes & tracked objects first
        if isinstance(decision.get("memory_notes"), str) and decision["memory_notes"].strip():
            sess.memory_notes = decision["memory_notes"].strip()[:2000]

        rec_objs = decision.get("record_objects")
        if isinstance(rec_objs, list):
            for item in rec_objs[:16]:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                res = self._resolve_target_xyz(item, cams, default_z=TABLE_Z + 0.022)
                if res is not None:
                    sess.tracked_objects[str(item["id"])[:32]] = res[0]

        skill = str(decision.get("skill", "observe_wait")).strip().lower()
        params = decision.get("params") if isinstance(decision.get("params"), dict) else {}

        # Check finish request (enforce general home-return check if instruction mentions returning home!)
        if skill == "finish":
            inst_all = f"{sess.instruction} {sess.detailed_instruction}".lower()
            wants_home = any(k in inst_all for k in ("return", "initial pose", "home"))
            arms_home = (
                float(np.max(np.abs(obs.left.q - HOME_Q))) < 0.18
                and float(np.max(np.abs(obs.right.q - HOME_Q))) < 0.18
                and float(obs.left.grip_pos) > 0.78
                and float(obs.right.grip_pos) > 0.78
            )
            if wants_home and not arms_home:
                logger.info("[TVWLA v7] Auto-executing return_home before finish as requested by instruction.")
                skill = "return_home"
                params = {"arm": "both", "open_grippers": True}
            else:
                sess.finished = True
                sess.finish_summary = str(params.get("summary", decision.get("observation_summary", "done")))
                return None

        if skill == "triangulate_and_record":
            oid = str(params.get("object_id", "point_0"))[:32]
            res = self._resolve_target_xyz(params, cams, default_z=TABLE_Z + 0.022)
            if res is not None:
                sess.tracked_objects[oid] = res[0]
                sess.last_verify_report = {
                    "skill": "triangulate_and_record",
                    "object_id": oid,
                    "xyz": [round(float(v), 4) for v in res[0]],
                    "method": res[1],
                }
            else:
                sess.last_verify_report = {"skill": "triangulate_and_record", "error": "Could not resolve 3D point"}
            # 1-tick hold so next turn immediately sees recorded 3D point on image!
            return SkillExecutionState(
                skill_name="triangulate_and_record",
                arm="both",
                params=params,
                segments=[MotionSegment(kind="hold", arm="both", phase="wait", n_ticks=1)],
            )

        if skill == "observe_wait":
            n_steps = int(np.clip(int(params.get("steps", 25)), 1, 80))
            return SkillExecutionState(
                skill_name="observe_wait",
                arm="both",
                params=params,
                segments=[MotionSegment(kind="hold", arm="both", phase="wait", n_ticks=n_steps)],
            )

        if skill == "return_home":
            arm_sel = str(params.get("arm", "both")).lower()
            open_g = bool(params.get("open_grippers", True))
            segs: List[MotionSegment] = []
            # Lift any low arm straight up FIRST so returning home never sweeps through placed objects!
            for side in (("left", "right") if arm_sel == "both" else (arm_sel,)):
                if side not in ("left", "right"):
                    continue
                q_s = obs.left.q if side == "left" else obs.right.q
                fk_s = fk_x5a_world(side, q_s)["tcp"]
                if fk_s[2, 3] < TABLE_Z + 0.16 and float(np.linalg.norm(q_s - HOME_Q)) > 0.25:
                    p_lift = fk_s[:3, 3].copy()
                    p_lift[2] = max(p_lift[2] + 0.11, TABLE_Z + 0.18)
                    segs.append(
                        MotionSegment(
                            kind="cartesian",
                            arm=side,
                            phase="retract",
                            n_ticks=14,
                            p_target=_clamp_workspace(p_lift),
                            R_target=fk_s[:3, :3].copy(),
                            grip_left=(1.0 if (open_g and side == "left") else None),
                            grip_right=(1.0 if (open_g and side == "right") else None),
                            enable_residual=False,
                            allow_abort=False,
                        )
                    )
            if open_g:
                segs.append(
                    MotionSegment(
                        kind="gripper",
                        arm=arm_sel,
                        phase="retract",
                        n_ticks=8,
                        grip_left=(1.0 if arm_sel in ("both", "left") else None),
                        grip_right=(1.0 if arm_sel in ("both", "right") else None),
                    )
                )
            segs.append(
                MotionSegment(
                    kind="joint",
                    arm=arm_sel,
                    phase="retract",
                    n_ticks=24,
                    q_target_left=(HOME_Q.copy() if arm_sel in ("both", "left") else None),
                    q_target_right=(HOME_Q.copy() if arm_sel in ("both", "right") else None),
                    grip_left=(1.0 if (open_g and arm_sel in ("both", "left")) else None),
                    grip_right=(1.0 if (open_g and arm_sel in ("both", "right")) else None),
                )
            )
            return SkillExecutionState(skill_name="return_home", arm=arm_sel, params=params, segments=segs)

        # Arm-specific skills
        resolved = self._resolve_target_xyz(params, cams, default_z=TABLE_Z + 0.022)
        arm = str(params.get("arm", "")).lower()
        if arm not in ("left", "right"):
            if resolved is not None:
                arm = "left" if resolved[0][0] < 0.0 else "right"
            else:
                arm = "left"

        pitch = float(params.get("pitch_deg", 90.0))
        yaw = float(params.get("yaw_deg", 0.0))
        roll = float(params.get("roll_deg", 0.0))
        if resolved is not None:
            p_aux_chk = _clamp_workspace(resolved[0] + np.array([0.0, 0.0, 0.11]))
            R_des, _ = self._select_reachable_rotation(
                arm, resolved[0], pitch, yaw, roll, obs.left.q, obs.right.q, p_aux=p_aux_chk
            )
        else:
            R_des = grasp_tcp_rotation(pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll)

        # Reset ContactObserver & nominal delta history cleanly on each new arm skill
        sess.contact_observers[arm].reset()
        sess.prev_p_nom[arm] = None
        sess.prev_R_nom[arm] = None
        sess.last_dp_res[arm] = np.zeros(3, dtype=np.float64)
        sess.last_dg_res[arm] = 0.0
        sess.last_force_n[arm] = 0.0

        def _g_kwargs(val: Optional[float]) -> Dict[str, Optional[float]]:
            return {"grip_left": val} if arm == "left" else {"grip_right": val}

        if skill == "set_gripper":
            opening = float(np.clip(float(params.get("opening", 1.0)), 0.0, 1.0))
            n_t = int(np.clip(int(params.get("steps", 14)), 4, 30))
            return SkillExecutionState(
                skill_name="set_gripper",
                arm=arm,
                params=params,
                segments=[MotionSegment(kind="gripper", arm=arm, phase="grasp", n_ticks=n_t, **_g_kwargs(opening))],
            )

        if skill == "rotate_wrist":
            delta_rad = math.radians(float(params.get("delta_roll_deg", 90.0)))
            n_t = int(np.clip(int(params.get("steps", 20)), 6, 40))
            q_cur = (obs.left.q if arm == "left" else obs.right.q).copy()
            q_tgt = q_cur.copy()
            q_tgt[5] = float(np.clip(q_tgt[5] + delta_rad, JOINT_LIMITS_LOW[5], JOINT_LIMITS_HIGH[5]))
            return SkillExecutionState(
                skill_name="rotate_wrist",
                arm=arm,
                params=params,
                segments=[
                    MotionSegment(
                        kind="joint",
                        arm=arm,
                        phase="insert",
                        n_ticks=n_t,
                        q_target_left=(q_tgt if arm == "left" else None),
                        q_target_right=(q_tgt if arm == "right" else None),
                    )
                ],
            )

        if skill == "inspect_point":
            if resolved is None:
                return SkillExecutionState("inspect_point", arm, params, [MotionSegment("hold", "both", "wait", 1)])
            p_base = resolved[0]
            h_above = float(np.clip(float(params.get("height_above_m", 0.16)), 0.08, 0.28))
            p_view = _clamp_workspace(p_base + np.array([0.0, 0.0, h_above]))
            carrying = sess.last_cmd_grip[arm] < 0.25
            view_pitch = 90.0 if carrying else float(params.get("pitch_deg", 90.0))
            R_view, _ = self._select_reachable_rotation(
                arm, p_view, view_pitch, yaw, roll, obs.left.q, obs.right.q
            )
            return SkillExecutionState(
                skill_name="inspect_point",
                arm=arm,
                params={**params, "resolved": p_base.round(4).tolist()},
                segments=[
                    MotionSegment(
                        kind="cartesian",
                        arm=arm,
                        phase=("transport" if carrying else "approach"),
                        n_ticks=(30 if carrying else 22),
                        p_target=p_view,
                        R_target=R_view,
                        enable_residual=carrying,
                    )
                ],
            )

        if skill == "move_tcp":
            if resolved is None:
                return SkillExecutionState("move_tcp", arm, params, [MotionSegment("hold", "both", "wait", 1)])
            spd = float(np.clip(float(params.get("speed_scale", 1.0)), 0.25, 2.0))
            n_t = int(np.clip(round(20 / spd), 8, 45))
            g_opt = None if params.get("gripper") is None else float(np.clip(float(params["gripper"]), 0.0, 1.0))
            return SkillExecutionState(
                skill_name="move_tcp",
                arm=arm,
                params=params,
                segments=[
                    MotionSegment(
                        kind="cartesian",
                        arm=arm,
                        phase="transport",
                        n_ticks=n_t,
                        p_target=resolved[0],
                        R_target=R_des,
                        enable_residual=True,
                        **_g_kwargs(g_opt),
                    )
                ],
            )

        if skill == "pick":
            if resolved is None:
                sess.failed_attempts.append("pick missing resolvable target")
                return SkillExecutionState("pick", arm, params, [MotionSegment("hold", "both", "wait", 1)])
            p_obj = resolved[0]
            app_h = float(np.clip(float(params.get("approach_height_m", 0.11)), 0.05, 0.22))
            lift_h = float(np.clip(float(params.get("lift_height_m", 0.13)), 0.06, 0.24))
            close_g = float(np.clip(float(params.get("close_gripper", 0.0)), 0.0, 0.5))
            p_pre = _clamp_workspace(p_obj + np.array([0.0, 0.0, app_h]))
            p_grasp = _clamp_workspace(p_obj, min_z=TABLE_Z + 0.008)
            p_lift = _clamp_workspace(p_obj + np.array([0.0, 0.0, lift_h]))
            segs = [
                MotionSegment("cartesian", arm, "approach", 22, p_pre, R_des, enable_residual=False, **_g_kwargs(1.0)),
                MotionSegment("cartesian", arm, "descend", 20, p_grasp, R_des, enable_residual=False, **_g_kwargs(1.0)),
                MotionSegment("gripper", arm, "grasp", 18, enable_residual=False, **_g_kwargs(close_g)),
                MotionSegment("cartesian", arm, "lift", 22, p_lift, R_des, enable_residual=True, **_g_kwargs(close_g)),
            ]
            return SkillExecutionState(skill_name="pick", arm=arm, params={**params, "resolved": p_obj.round(4).tolist()}, segments=segs)

        if skill == "place":
            if resolved is None:
                sess.failed_attempts.append("place missing resolvable target")
                return SkillExecutionState("place", arm, params, [MotionSegment("hold", "both", "wait", 1)])
            p_tgt = resolved[0]
            app_h = float(np.clip(float(params.get("approach_height_m", 0.11)), 0.05, 0.22))
            ret_h = float(np.clip(float(params.get("retreat_height_m", 0.12)), 0.06, 0.24))
            p_above = _clamp_workspace(p_tgt + np.array([0.0, 0.0, app_h]))
            p_place = _clamp_workspace(p_tgt, min_z=TABLE_Z + 0.020)
            p_ret = _clamp_workspace(p_tgt + np.array([0.0, 0.0, ret_h]))
            g_hold = sess.last_cmd_grip[arm]
            segs = [
                MotionSegment("cartesian", arm, "transport", 30, p_above, R_des, enable_residual=True, **_g_kwargs(g_hold)),
                MotionSegment("cartesian", arm, "place", 22, p_place, R_des, enable_residual=True, **_g_kwargs(g_hold)),
                MotionSegment("gripper", arm, "place", 12, enable_residual=False, **_g_kwargs(1.0)),
                MotionSegment("cartesian", arm, "retract", 16, p_ret, R_des, enable_residual=False, allow_abort=False, **_g_kwargs(1.0)),
            ]
            return SkillExecutionState(skill_name="place", arm=arm, params={**params, "resolved": p_tgt.round(4).tolist()}, segments=segs)

        if skill == "insert":
            if resolved is None:
                sess.failed_attempts.append("insert missing resolvable target")
                return SkillExecutionState("insert", arm, params, [MotionSegment("hold", "both", "wait", 1)])
            p_tgt = resolved[0]
            app_h = float(np.clip(float(params.get("approach_height_m", 0.10)), 0.04, 0.20))
            ret_h = float(np.clip(float(params.get("retreat_height_m", 0.12)), 0.06, 0.22))
            release = bool(params.get("release", True))
            p_above = _clamp_workspace(p_tgt + np.array([0.0, 0.0, app_h]))
            p_ins = _clamp_workspace(p_tgt, min_z=TABLE_Z + 0.020)
            p_ret = _clamp_workspace(p_tgt + np.array([0.0, 0.0, ret_h]))
            g_hold = sess.last_cmd_grip[arm]
            segs = [
                MotionSegment("cartesian", arm, "transport", 30, p_above, R_des, enable_residual=True, **_g_kwargs(g_hold)),
                MotionSegment("cartesian", arm, "insert", 30, p_ins, R_des, enable_residual=True, **_g_kwargs(g_hold)),
            ]
            if release:
                segs.append(MotionSegment("gripper", arm, "insert", 12, enable_residual=False, **_g_kwargs(1.0)))
                segs.append(
                    MotionSegment("cartesian", arm, "retract", 16, p_ret, R_des, enable_residual=False, allow_abort=False, **_g_kwargs(1.0))
                )
            return SkillExecutionState(skill_name="insert", arm=arm, params={**params, "resolved": p_tgt.round(4).tolist()}, segments=segs)

        if skill == "push_slide":
            r_start = self._resolve_target_xyz(params, cams, uv_key="start_head_uv", xyz_key="start_xyz", default_z=TABLE_Z + 0.020)
            r_end = self._resolve_target_xyz(params, cams, uv_key="end_head_uv", xyz_key="end_xyz", default_z=TABLE_Z + 0.020)
            if r_start is None or r_end is None:
                return SkillExecutionState("push_slide", arm, params, [MotionSegment("hold", "both", "wait", 1)])
            p_s, p_e = r_start[0], r_end[0]
            g_push = float(np.clip(float(params.get("gripper", 0.0)), 0.0, 1.0))
            segs = [
                MotionSegment("cartesian", arm, "approach", 18, _clamp_workspace(p_s + np.array([0, 0, 0.10])), R_des, **_g_kwargs(g_push)),
                MotionSegment("cartesian", arm, "descend", 14, p_s, R_des, **_g_kwargs(g_push)),
                MotionSegment("cartesian", arm, "transport", 24, p_e, R_des, enable_residual=True, **_g_kwargs(g_push)),
                MotionSegment("cartesian", arm, "retract", 14, _clamp_workspace(p_e + np.array([0, 0, 0.11])), R_des, allow_abort=False, **_g_kwargs(g_push)),
            ]
            return SkillExecutionState(skill_name="push_slide", arm=arm, params=params, segments=segs)

        if skill == "press_point":
            if resolved is None:
                return SkillExecutionState("press_point", arm, params, [MotionSegment("hold", "both", "wait", 1)])
            p_s = resolved[0]
            depth = float(np.clip(float(params.get("press_depth_m", 0.015)), 0.005, 0.045))
            p_dn = _clamp_workspace(p_s - np.array([0.0, 0.0, depth]), min_z=TABLE_Z + 0.006)
            segs = [
                MotionSegment("cartesian", arm, "approach", 18, _clamp_workspace(p_s + np.array([0, 0, 0.09])), R_des, **_g_kwargs(0.0)),
                MotionSegment("cartesian", arm, "insert", 14, p_dn, R_des, enable_residual=True, **_g_kwargs(0.0)),
                MotionSegment("cartesian", arm, "retract", 14, _clamp_workspace(p_s + np.array([0, 0, 0.10])), R_des, allow_abort=False, **_g_kwargs(0.0)),
            ]
            return SkillExecutionState(skill_name="press_point", arm=arm, params=params, segments=segs)

        if skill == "tilt_pour":
            if resolved is None:
                return SkillExecutionState("tilt_pour", arm, params, [MotionSegment("hold", "both", "wait", 1)])
            p_pour = resolved[0]
            tilt_deg = float(params.get("tilt_angle_deg", 95.0))
            hold_steps = int(np.clip(int(params.get("hold_steps", 20)), 5, 45))
            ret_up = bool(params.get("return_upright", True))
            g_hold = sess.last_cmd_grip[arm]
            R_upright = grasp_tcp_rotation(pitch_deg=15.0, yaw_deg=yaw, roll_deg=roll)
            R_tilted = grasp_tcp_rotation(pitch_deg=15.0, yaw_deg=yaw, roll_deg=roll + tilt_deg)
            segs = [
                MotionSegment("cartesian", arm, "transport", 22, p_pour, R_upright, enable_residual=True, **_g_kwargs(g_hold)),
                MotionSegment("cartesian", arm, "insert", 18, p_pour, R_tilted, enable_residual=True, **_g_kwargs(g_hold)),
                MotionSegment("gripper", arm, "insert", hold_steps, **_g_kwargs(g_hold)),
            ]
            if ret_up:
                segs.append(MotionSegment("cartesian", arm, "retract", 16, p_pour, R_upright, allow_abort=False, **_g_kwargs(g_hold)))
            return SkillExecutionState(skill_name="tilt_pour", arm=arm, params=params, segments=segs)

        logger.warning("[TVWLA v7] Unknown skill %r; falling back to short observe_wait", skill)
        return SkillExecutionState("observe_wait", "both", params, [MotionSegment("hold", "both", "wait", 5)])

    def _run_vlm_turn(self, obs: _V7Obs) -> Tuple[Dict[str, Any], Dict[str, CameraModel]]:
        """Invoke frozen Qwen3.8-Max with annotated multi-view RGB + proprioception + EpisodeMemory."""
        sess = self.session
        assert self.vlm is not None
        cams = self.camera_rig.build_cameras(obs.left.q, obs.right.q, obs.vision_meta)

        fk_l = fk_x5a_world("left", obs.left.q)["tcp"][:3, 3]
        fk_r = fk_x5a_world("right", obs.right.q)["tcp"][:3, 3]

        images: List[Tuple[str, np.ndarray]] = []
        # NOTE: Never draw stale memory_points onto the RGB image (they can fool the VLM into thinking
        # a moved/disappeared cue or object is still physically present!). Tracked XYZ are provided in JSON state.
        if obs.head_rgb is not None:
            head_ann = annotate_camera_for_vlm(
                obs.head_rgb,
                cams["cam_head"],
                tcp_left=fk_l,
                tcp_right=fk_r,
                memory_points=None,
                draw_table_grid=True,
            )
            images.append(("cam_head (640x480, yellow=100px grid & 50px ruler, cyan=10cm table XY grid at z=0.765)", head_ann))

        # Include wrist views when arms are away from home OR on turn 0 / inspect turns
        left_active = float(np.linalg.norm(obs.left.q - HOME_Q)) > 0.20 or sess.vlm_turn == 0
        right_active = float(np.linalg.norm(obs.right.q - HOME_Q)) > 0.20 or sess.vlm_turn == 0
        if obs.left_wrist_rgb is not None and left_active:
            lw_ann = annotate_camera_for_vlm(
                obs.left_wrist_rgb, cams["cam_left_wrist"], tcp_left=fk_l, memory_points=None
            )
            images.append(("cam_left_wrist (640x480, white DROP=table point directly under jaws, red=+-X3cm, green=+-Y3cm)", lw_ann))
        if obs.right_wrist_rgb is not None and right_active:
            rw_ann = annotate_camera_for_vlm(
                obs.right_wrist_rgb, cams["cam_right_wrist"], tcp_right=fk_r, memory_points=None
            )
            images.append(("cam_right_wrist (640x480, white DROP=table point directly under jaws, red=+-X3cm, green=+-Y3cm)", rw_ann))

        if self.save_debug_dir is not None and images:
            self.save_debug_dir.mkdir(parents=True, exist_ok=True)
            from PIL import Image

            for lbl, arr in images:
                tag = "head" if lbl.startswith("cam_head") else ("left_wrist" if "left_wrist" in lbl else "right_wrist")
                Image.fromarray(arr).save(self.save_debug_dir / f"turn_{sess.vlm_turn:02d}_{tag}.jpg", quality=85)

        hold_l, gap_l = gripper_holding_object(obs.left.grip_pos, sess.last_cmd_grip["left"])
        hold_r, gap_r = gripper_holding_object(obs.right.grip_pos, sess.last_cmd_grip["right"])

        state_block = {
            "turn": sess.vlm_turn,
            "sim_step": sess.step_count,
            "left_arm": {
                "tcp_xyz": [round(float(v), 4) for v in fk_l],
                "q_rad": [round(float(v), 3) for v in obs.left.q],
                "gripper_obs": round(float(obs.left.grip_pos), 3),
                "holding_object": hold_l,
                "est_gap_mm": round(gap_l * 1000.0, 1),
                "at_home": bool(float(np.max(np.abs(obs.left.q - HOME_Q))) < 0.18),
            },
            "right_arm": {
                "tcp_xyz": [round(float(v), 4) for v in fk_r],
                "q_rad": [round(float(v), 3) for v in obs.right.q],
                "gripper_obs": round(float(obs.right.grip_pos), 3),
                "holding_object": hold_r,
                "est_gap_mm": round(gap_r * 1000.0, 1),
                "at_home": bool(float(np.max(np.abs(obs.right.q - HOME_Q))) < 0.18),
            },
            "tracked_objects_world_xyz": {
                k: [round(float(v), 4) for v in p] for k, p in sess.tracked_objects.items()
            },
            "memory_notes": sess.memory_notes,
            "last_verify_effect": sess.last_verify_report,
            "recent_rsi_failures": sess.failed_attempts[-4:],
        }

        prompt = (
            f"=== OFFICIAL TASK INSTRUCTION ===\n{sess.instruction}\n\n"
            + (f"=== OFFICIAL DETAILED DESCRIPTION ===\n{sess.detailed_instruction}\n\n" if sess.detailed_instruction else "")
            + f"=== CURRENT ROBOT & EPISODE MEMORY STATE ===\n{json.dumps(state_block, ensure_ascii=False, indent=2)}\n\n"
            + "Choose the next single general-purpose skill and return ONLY valid JSON."
        )

        # Keep last 8 concise text summaries as episode-local turn history
        history = sess.turn_history[-8:]
        t0 = time.perf_counter()
        try:
            decision = self.vlm.infer_json(  # type: ignore[call-arg]
                prompt=prompt,
                images=images,
                system_prompt=self.system_prompt,
                history=history,
                max_tokens=1400,
                max_image_side=640,
            )
        except Exception as exc:
            logger.warning("[TVWLA v7] VLM JSON parse failed (%s); retrying with strict JSON repair prompt.", exc)
            try:
                decision = self.vlm.infer_json(  # type: ignore[call-arg]
                    prompt=(
                        prompt
                        + "\n\nCRITICAL: Your previous response could not be parsed as JSON. "
                        "Output ONLY a single compact valid JSON object starting with '{' and ending with '}', "
                        "keeping text strings brief (<160 chars)."
                    ),
                    images=images[:1],
                    system_prompt=self.system_prompt,
                    history=history[-3:],
                    max_tokens=1200,
                    max_image_side=640,
                )
            except Exception as exc2:
                logger.error("[TVWLA v7] VLM JSON retry failed (%s); falling back to brief observe_wait.", exc2)
                decision = {
                    "observation_summary": "VLM JSON parse fallback",
                    "memory_notes": sess.memory_notes,
                    "rsi_reflection": f"JSON parse error recovered via observe_wait: {exc2}",
                    "record_objects": [],
                    "skill": "observe_wait",
                    "params": {"steps": 2, "reason": "json_parse_recovery"},
                }
        dt_ms = (time.perf_counter() - t0) * 1000.0

        sess.turn_history.append(
            {
                "role": "assistant",
                "text": json.dumps(
                    {
                        "turn": sess.vlm_turn,
                        "skill": decision.get("skill"),
                        "params": decision.get("params"),
                        "memory_notes": decision.get("memory_notes", "")[:240],
                    },
                    ensure_ascii=False,
                ),
            }
        )
        sess.trace_log.append(
            {
                "turn": sess.vlm_turn,
                "sim_step": sess.step_count,
                "vlm_ms": round(dt_ms, 1),
                "skill": decision.get("skill"),
                "params": decision.get("params"),
                "observation_summary": decision.get("observation_summary", ""),
                "memory_notes": decision.get("memory_notes", ""),
                "rsi_reflection": decision.get("rsi_reflection", ""),
                "prev_verify": dict(sess.last_verify_report),
            }
        )
        sess.vlm_turn += 1
        return decision, cams

    def get_action(self) -> List[Dict[str, Any]]:
        """Official XPolicyLab get_action(): returns action chunk, wait sentinel, or finish sentinel."""
        sess = self.session
        obs = sess.last_obs
        if obs is None:
            return [self._build_action_dict(HOME_Q, 1.0, HOME_Q, 1.0)]

        # 1. Offline / debug mode (EVAL_ENV_TYPE=debug with use_vlm=False)
        if not self.use_vlm or self.vlm is None:
            hold = self._hold_action()
            return [hold, hold]

        # 2. If task already finished cleanly
        if sess.finished:
            if self.non_blocking_wait:
                return list(self.FINISH_SENTINEL)
            return [self._hold_action()]

        # 3. If a slow-loop VLM planning call is in flight
        if sess.pending_future is not None:
            if not sess.pending_future.done():
                if self.non_blocking_wait:
                    time.sleep(0.05)
                    return list(self.WAIT_SENTINEL)
                decision, cams = sess.pending_future.result()
            else:
                decision, cams = sess.pending_future.result()
            sess.pending_future = None
            sess.active_skill = self._compile_skill(decision, cams)
            if sess.finished:
                return list(self.FINISH_SENTINEL) if self.non_blocking_wait else [self._hold_action()]

        # 4. Need a new slow-loop VLM decision?
        if sess.active_skill is None:
            if sess.vlm_turn >= self.max_vlm_turns:
                sess.finished = True
                sess.finish_summary = f"Reached max_vlm_turns={self.max_vlm_turns}"
                return list(self.FINISH_SENTINEL) if self.non_blocking_wait else [self._hold_action()]

            if self.non_blocking_wait:
                sess.pending_started_at = time.perf_counter()
                sess.pending_future = self._executor.submit(self._run_vlm_turn, obs)
                return list(self.WAIT_SENTINEL)
            else:
                decision, cams = self._run_vlm_turn(obs)
                sess.active_skill = self._compile_skill(decision, cams)
                if sess.finished:
                    return [self._hold_action()]

        # 5. Execute closed-loop fast-loop micro-chunk (1..micro_chunk_steps ticks at 25 Hz)
        chunk: List[Dict[str, np.ndarray]] = []
        for chunk_i in range(self.micro_chunk_steps):
            act, seg_skill_done = self._step_active_skill_tick(fresh_obs=(chunk_i == 0))
            chunk.append(act)
            if seg_skill_done:
                self._finalize_skill_verify()
                break
            # Yield early on segment boundary when starting a gripper/grasp or after abort so next tick sees fresh obs!
            if sess.active_skill is not None and sess.active_skill.seg_idx < len(sess.active_skill.segments):
                cur_seg = sess.active_skill.segments[sess.active_skill.seg_idx]
                if cur_seg.tick == 0:
                    break

        self.last_diagnostics = {
            "vlm_turn": sess.vlm_turn,
            "step_count": sess.step_count,
            "active_skill": sess.active_skill.skill_name if sess.active_skill else None,
            "finished": sess.finished,
            "last_verify": dict(sess.last_verify_report),
        }
        return chunk if chunk else [self._hold_action()]

    def get_action_batch(self, env_idx_list: Optional[Sequence[int]] = None) -> List[List[Dict[str, Any]]]:
        n = 1 if env_idx_list is None else len(env_idx_list)
        if n != 1:
            raise NotImplementedError("TVWLA_Harness uses eval_batch=false (1 environment per policy server).")
        return [self.get_action()]
