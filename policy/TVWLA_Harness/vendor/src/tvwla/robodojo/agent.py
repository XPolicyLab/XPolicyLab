"""RoboDojoAgent: competition-compliant bimanual TVWLA v6.5 agent (official XPolicyLab protocol).

Key guarantees:
  * Exact XPolicyLab ModelTemplate API:
      reset() / update_obs(obs) / update_obs_batch(obs_list) /
      get_action() -> list[dict[str, np.ndarray]] /
      get_action_batch(env_idx_list=None) -> list[list[dict[str, np.ndarray]]]
  * Authentic bimanual ARX X5 kinematics via `BimanualHarness.from_dual_arm_config(cfg)` with
    distinct `left_tcp` / `right_tcp` chains and real-time cross-arm CBF collision avoidance.
  * Pure-RGB multi-object perception (`RoboDojoRGBPerceptor`, head + wrist RGB, zero depth / zero oracle
    injection in competition mode) -> 16D `O_grasp` -> `EpisodeMemory` -> `TaskDecomposer` ->
    `SkillPlanner` -> 20-skill `AtomicSkillLibrary` -> confidence-gated `Mini-TWM + Residual PPO` ->
    cross-arm CBF `DiffIKQPSolver` -> `EffectVerifier` -> `LocalCorrect` / `SafeRetract` / `RSIReflect`.
  * Strict competition freezing via `CompetitionComplianceGuard`: missing checkpoint paths raise
    `FileNotFoundError`; weights, prompts, skills, URDF, and config are SHA-256 fingerprinted and
    checked on every reset / episode end; per-env sessions are strictly isolated and cleared on reset.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from tvwla.config import TVWLAConfig, load_config
from tvwla.embodiment.bimanual_harness import ArmSide, BimanualHarness
from tvwla.fast_loop.reflex import TactileReflexEngine
from tvwla.llm.protocol import VLMClientProtocol
from tvwla.math_utils.lie import exp_so3, log_so3
from tvwla.math_utils.trajectory import SE3TrajectoryInterpolator
from tvwla.orchestrator.skill_planner import SkillPlanner
from tvwla.orchestrator.task_decomposer import TaskDecomposer
from tvwla.orchestrator.verify import EffectVerifier, VerifyInputs, task_end_check
from tvwla.robodojo.adapter import NormalizedRoboDojoObs, RoboDojoAdapter
from tvwla.robodojo.compliance import (
    CompetitionComplianceGuard,
    ComplianceViolationError,
    SystemFingerprint,
    collect_runtime_prompts,
)
from tvwla.robodojo.contact_observer import ContactObserver
from tvwla.robodojo.perception import RoboDojoRGBPerceptor
from tvwla.schemas.ipc import ExecutionEvent, ExecutionStatus, FailureType, SE3Waypoint, SkillCommand
from tvwla.schemas.memory import EpisodeMemory, FailureRecord
from tvwla.schemas.robot import ControlOutput, RobotFeedback, TactileFrame
from tvwla.schemas.state import FailedAttempt, GraspObjectState, HarnessState, SkillDecision, VerifyRecord
from tvwla.tactile.gating import GateMode
from tvwla.tactile.mini_twm import MiniTWM
from tvwla.tactile.residual_ppo import ResidualPPOPolicy
from tvwla.tactile.trainer import OnlineORLTrainer
from tvwla.tools.atomic_skills import AtomicSkillLibrary, SkillContext

_GRASP_CANON = {"grasp", "regrasp"}
_RELEASE_CANON = {"place", "release", "insert"}


def parse_in_episode_demo(demo: Optional[Dict[str, Any]]) -> Tuple[Optional[str], List[str]]:
    """Extract a high-level semantic summary & object order from an official in-episode demonstration.

    Does NOT store or replay joint trajectories; only extracts symbolic ordering so the frozen planner
    can generate fresh geometric skill parameters against live observations.
    """
    if not demo:
        return None, []
    order: List[str] = []
    if isinstance(demo.get("object_order"), list):
        order = [str(x) for x in demo["object_order"] if x]
    elif isinstance(demo.get("steps"), list):
        for st in demo["steps"]:
            if isinstance(st, dict) and st.get("object"):
                lbl = str(st["object"])
                if not order or order[-1] != lbl:
                    order.append(lbl)
    summary_parts: List[str] = []
    if demo.get("summary"):
        summary_parts.append(str(demo["summary"]))
    if order:
        summary_parts.append(f"Demonstrated object order: {' -> '.join(order)}")
    if isinstance(demo.get("steps"), list):
        step_desc = [
            f"{s.get('action', s.get('skill', 'act'))}({s.get('object', '')})"
            for s in demo["steps"]
            if isinstance(s, dict)
        ]
        if step_desc:
            summary_parts.append("Steps: " + "; ".join(step_desc))
    return ("; ".join(summary_parts) if summary_parts else None), order


@dataclass
class RoboDojoEnvSession:
    """Strictly isolated per-environment runtime & StateGraph execution state (cleared at episode end)."""

    env_id: str
    instruction: str
    memory: EpisodeMemory
    observers: Dict[str, ContactObserver]
    reflex: Dict[str, TactileReflexEngine]
    last_targets: Dict[str, Tuple[np.ndarray, float]] = field(default_factory=dict)
    prev_q: Dict[str, np.ndarray] = field(default_factory=dict)
    prev_p_des: Dict[str, np.ndarray] = field(default_factory=dict)
    prev_R_des: Dict[str, np.ndarray] = field(default_factory=dict)
    last_obs: Optional[NormalizedRoboDojoObs] = None
    step_index: int = 0
    demo_summary: Optional[str] = None
    zones: Dict[str, np.ndarray] = field(default_factory=dict)
    place_target: Optional[List[float]] = None

    # Full slow-loop StateGraph state (unified with TVWLAGraphNodes!)
    phase_state: str = "PERCEIVE"  # PERCEIVE | DECOMPOSE | PLAN | EXECUTE_APPROACH | WRIST_REFINE | EXECUTE_SKILL | VERIFY | SAFE_RETRACT | RSI_REFLECT | TASK_END | DONE
    planned: bool = False
    active_arm: ArmSide = "right"
    active_object_id: Optional[str] = None
    active_subgoal_id: Optional[str] = None
    active_decision: Optional[SkillDecision] = None
    active_cmd: Optional[SkillCommand] = None
    interpolator: Optional[SE3TrajectoryInterpolator] = None
    arrivals: List[SE3Waypoint] = field(default_factory=list)
    arr_idx: int = 0
    settle_ticks: int = 0
    t_nom: float = 0.0
    pre_obj_pos: Optional[np.ndarray] = None
    pre_tcp_pos: Optional[np.ndarray] = None
    pre_tcp_rot: Optional[np.ndarray] = None
    peak_contact_force_n: float = 0.0
    max_tilt_rad: float = 0.0
    needs_verification: bool = False
    cautious_ticks: int = 0
    last_event: Optional[ExecutionEvent] = None
    last_verify: Optional[VerifyRecord] = None
    verify_settle_ticks: int = 0
    verify_obs_first: Optional[np.ndarray] = None
    reobserve_count: int = 0
    local_fix_count: int = 0
    retry_count: int = 0
    prep_steps: int = 0
    last_skill_was_prep: bool = False
    tried_skills: List[FailedAttempt] = field(default_factory=list)
    last_failure_type: Optional[str] = None
    failure_reason: Optional[str] = None
    task_complete: bool = False
    target_grip: Dict[str, float] = field(default_factory=dict)  # normalized [0, 1]


class RoboDojoAgent:
    """Frozen-capable bimanual TVWLA v6.5 agent exposing official XPolicyLab ModelTemplate methods."""

    def __init__(
        self,
        cfg: TVWLAConfig,
        vlm_client: Optional[VLMClientProtocol] = None,
        checkpoint_path: Optional[str | Path] = None,
        has_force_control: bool = False,
        allow_external_objects: bool = False,
        weight_init_seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.compliance = CompetitionComplianceGuard(cfg.run_mode)
        # Competition mode NEVER accepts externally injected oracle object lists!
        self.allow_external_objects = bool(allow_external_objects and not self.compliance.is_competition)

        # Authentic dual-arm kinematics with separate left_tcp / right_tcp chains & cross-arm CBF
        self.bimanual = BimanualHarness.from_dual_arm_config(cfg)
        self.arm_harnesses = self.bimanual.arms
        self.adapter = RoboDojoAdapter(cfg.robodojo, self.arm_harnesses, has_force_control=has_force_control)
        self.perceptor = RoboDojoRGBPerceptor(
            cam_cfg=cfg.robodojo.head_camera,
            vlm_client=vlm_client,
            use_vlm=(vlm_client is not None),
        )

        # Shared <1M fast-loop AI kernel (exact 463,634 params across embodiments)
        # Deterministic seed guarantees identical fingerprints across identical initializations;
        # explicitly supplied missing checkpoint_path ALWAYS raises FileNotFoundError (P2-01).
        with torch.random.fork_rng():
            torch.manual_seed(int(weight_init_seed))
            self.twm = MiniTWM(cfg.tactile_world_model)
            self.ppo = ResidualPPOPolicy(cfg.residual_ppo)
        if checkpoint_path is not None:
            ckpt = Path(checkpoint_path)
            if not ckpt.is_file():
                raise FileNotFoundError(f"Requested checkpoint file does not exist: {ckpt}")
            OnlineORLTrainer.load_checkpoint(ckpt, self.twm, self.ppo)
        self._weight_lock = threading.Lock()

        # Shared frozen slow-loop tools (identical modules to TVWLAHarnessApp!)
        self.skill_lib = AtomicSkillLibrary(default_tilted_deg=cfg.skills.default_tilted_deg)
        self.decomposer = TaskDecomposer(vlm_client=vlm_client, use_llm=(vlm_client is not None))
        self.skill_planner = SkillPlanner(
            vlm_client=vlm_client,
            use_llm=(vlm_client is not None),
            default_tilted_deg=cfg.skills.default_tilted_deg,
            skill_lib=self.skill_lib,
        )
        self.verifier = EffectVerifier(cfg.verify)
        self._prompts = collect_runtime_prompts()
        self.fingerprint: SystemFingerprint = self.compliance.freeze(
            self.twm, self.ppo, self.skill_lib, self.cfg, self._prompts
        )

        # Isolated concurrent environment sessions & diagnostics
        self._sessions: Dict[str, RoboDojoEnvSession] = {}
        self._last_batch_env_ids: List[str] = []
        self.last_diagnostics: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path,
        vlm_client: Optional[VLMClientProtocol] = None,
        checkpoint_path: Optional[str | Path] = None,
        **kwargs: Any,
    ) -> "RoboDojoAgent":
        return cls(load_config(config_path), vlm_client=vlm_client, checkpoint_path=checkpoint_path, **kwargs)

    @property
    def total_trainable_params(self) -> int:
        return sum(p.numel() for p in self.twm.parameters()) + sum(p.numel() for p in self.ppo.parameters())

    @staticmethod
    def _norm_env_id(env_id: Union[int, str]) -> str:
        return f"env_{env_id}" if isinstance(env_id, int) else str(env_id)

    def get_session(self, env_id: Union[int, str] = "env_0") -> RoboDojoEnvSession:
        eid = self._norm_env_id(env_id)
        if eid not in self._sessions:
            self._init_session(eid, instruction="", demo=None)
        return self._sessions[eid]

    def _init_session(
        self, env_id: str, instruction: str = "", demo: Optional[Dict[str, Any]] = None
    ) -> RoboDojoEnvSession:
        mem = EpisodeMemory()
        demo_summary, demo_order = parse_in_episode_demo(demo)
        if demo_order:
            mem.demo_order = list(demo_order)
        observers = self.adapter.make_observers()
        reflex = {
            arm: TactileReflexEngine(self.cfg, self.twm, self.ppo, self._weight_lock)
            for arm in self.cfg.robodojo.arms
        }
        default_grips = {arm: 1.0 for arm in self.cfg.robodojo.arms}
        sess = RoboDojoEnvSession(
            env_id=env_id,
            instruction=instruction,
            memory=mem,
            observers=observers,
            reflex=reflex,
            demo_summary=demo_summary,
            target_grip=default_grips,
            active_arm="right",
        )
        self._sessions[env_id] = sess
        return sess

    # ================================================================== XPolicyLab API
    def reset(
        self,
        instruction: str = "",
        env_id: Optional[Union[int, str]] = None,
        demo: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Reset policy state (supports 0-arg official XPolicyLab `reset()` and per-env reset)."""
        self.compliance.assert_integrity(self.twm, self.ppo, self.skill_lib, self.cfg, self._prompts)
        if env_id is None:
            for sess in self._sessions.values():
                sess.memory.reset()
                for obs in sess.observers.values():
                    obs.reset()
            self._sessions.clear()
            self._last_batch_env_ids.clear()
            self.last_diagnostics.clear()
            if instruction or demo is not None:
                self._init_session("env_0", instruction=instruction, demo=demo)
            return
        eid = self._norm_env_id(env_id)
        self._init_session(eid, instruction=instruction, demo=demo)

    def update_obs(self, raw_obs: Dict[str, Any], env_id: Union[int, str] = "env_0") -> NormalizedRoboDojoObs:
        """Ingest one 25 Hz official RoboDojo observation, updating ContactObserver and EpisodeMemory."""
        eid = self._norm_env_id(env_id)
        sess = self.get_session(eid)
        norm = self.adapter.decode_observation(
            raw_obs=raw_obs,
            observers=sess.observers,
            last_targets=sess.last_targets,
            prev_q=sess.prev_q,
            step_index=sess.step_index,
            default_instruction=sess.instruction,
        )
        sess.last_obs = norm
        sess.step_index += 1
        if norm.instruction and not sess.instruction:
            sess.instruction = norm.instruction
        for arm, ap in norm.arms.items():
            sess.prev_q[arm] = ap.q.copy()
        if not sess.memory.initial_robot_pose:
            sess.memory.initial_robot_pose = [
                float(x) for arm in self.cfg.robodojo.arms for x in norm.arms[arm].q
            ]

        # Official in-episode demo payload if attached to observation
        if sess.demo_summary is None and isinstance(raw_obs.get("demo"), dict):
            ds, dorder = parse_in_episode_demo(raw_obs["demo"])
            sess.demo_summary = ds
            if dorder:
                sess.memory.demo_order = list(dorder)

        # In research mode ONLY (and when explicitly enabled), allow structured test detections
        if self.allow_external_objects and isinstance(raw_obs.get("objects"), list) and raw_obs["objects"]:
            dets: List[Tuple[str, GraspObjectState]] = []
            for item in raw_obs["objects"]:
                if isinstance(item, dict) and "o_grasp" in item:
                    og = (
                        item["o_grasp"]
                        if isinstance(item["o_grasp"], GraspObjectState)
                        else GraspObjectState.model_validate(item["o_grasp"])
                    )
                    dets.append((str(item.get("label", "object")), og))
            if dets:
                sess.memory.observe(dets, t=norm.timestamp_s, camera="external_research")

        # Pure-RGB perception when in PERCEIVE state (strictly from cam_head RGB pixels!)
        if sess.phase_state == "PERCEIVE":
            self._run_rgb_perception(sess, norm)
            if sess.memory.objects:
                sess.phase_state = "DECOMPOSE" if not sess.planned else "PLAN"

        if sess.phase_state == "DECOMPOSE" and sess.memory.objects:
            self._run_decompose(sess, norm)
        return norm

    def update_obs_batch(
        self,
        obs_batch: Union[List[Dict[str, Any]], Dict[Union[int, str], Dict[str, Any]]],
        env_idx_list: Optional[List[Union[int, str]]] = None,
    ) -> Union[List[NormalizedRoboDojoObs], Dict[str, NormalizedRoboDojoObs]]:
        """Update observations for a batch of environments (official `list[dict]` or legacy `dict`)."""
        if isinstance(obs_batch, dict):
            self._last_batch_env_ids = [self._norm_env_id(k) for k in obs_batch.keys()]
            return {self._norm_env_id(k): self.update_obs(v, env_id=k) for k, v in obs_batch.items()}
        if not isinstance(obs_batch, (list, tuple)):
            raise TypeError(f"update_obs_batch expects list[dict] or dict, got {type(obs_batch).__name__}")
        eids: List[str] = []
        results: List[NormalizedRoboDojoObs] = []
        for idx, obs in enumerate(obs_batch):
            if env_idx_list is not None and idx < len(env_idx_list):
                eid = self._norm_env_id(env_idx_list[idx])
            elif isinstance(obs, dict) and obs.get("env_id") is not None:
                eid = self._norm_env_id(obs["env_id"])
            else:
                eid = f"env_{idx}"
            eids.append(eid)
            results.append(self.update_obs(obs, env_id=eid))
        self._last_batch_env_ids = eids
        return results

    def get_action(self, env_id: Union[int, str] = "env_0") -> List[Dict[str, np.ndarray]]:
        """Step the full TVWLA v6.5 slow/fast loop and return an official XPolicyLab action chunk."""
        eid = self._norm_env_id(env_id)
        sess = self.get_session(eid)
        n_chunk = max(1, int(self.cfg.robodojo.action_chunk))
        if sess.last_obs is None:
            q_home = {arm: self.arm_harnesses[arm].home_q.copy() for arm in self.cfg.robodojo.arms}
            g_open = {arm: 1.0 for arm in self.cfg.robodojo.arms}
            self._record_diag(sess, {arm: GateMode.STABLE.value for arm in self.cfg.robodojo.arms})
            return self.adapter.pack_action(q_home, g_open, chunk=n_chunk)

        steps_out: List[Dict[str, np.ndarray]] = []
        for _ in range(n_chunk):
            j_targets, g_targets, diag_gates = self._step_single_tick(sess)
            ee_poses = {arm: self.arm_harnesses[arm].fk(j_targets[arm]) for arm in self.cfg.robodojo.arms}
            steps_out.append(self.adapter.pack_single_step(j_targets, g_targets, ee_poses=ee_poses))
            self._record_diag(sess, diag_gates)
        return steps_out

    def get_action_batch(
        self, env_idx_list: Optional[List[Union[int, str]]] = None
    ) -> List[List[Dict[str, np.ndarray]]]:
        """Return official XPolicyLab batched action chunks: `list[list[dict[str, np.ndarray]]]`."""
        if env_idx_list is not None:
            if len(env_idx_list) == len(self._last_batch_env_ids) and all(
                self._norm_env_id(e) not in self._sessions for e in env_idx_list
            ):
                eids = list(self._last_batch_env_ids)
            else:
                eids = [self._norm_env_id(e) for e in env_idx_list]
        elif self._last_batch_env_ids:
            eids = list(self._last_batch_env_ids)
        else:
            eids = [f"env_{i}" for i in range(max(1, int(self.cfg.robodojo.batch_size)))]
        return [self.get_action(env_id=eid) for eid in eids]

    def end_episode(self, env_id: Union[int, str] = "env_0") -> Dict[str, Any]:
        """Finalize episode, assert compliance integrity, and clear per-env memory in competition mode."""
        eid = self._norm_env_id(env_id)
        fp = self.compliance.assert_integrity(self.twm, self.ppo, self.skill_lib, self.cfg, self._prompts)
        sess = self._sessions.get(eid)
        summary = {
            "env_id": eid,
            "steps": sess.step_index if sess else 0,
            "progress": sess.memory.progress() if sess else 0.0,
            "task_complete": bool(sess.task_complete) if sess else False,
            "fingerprint": fp.combined_sha256,
            "run_mode": self.cfg.run_mode,
        }
        if sess is not None:
            sess.memory.reset()
            for obs in sess.observers.values():
                obs.reset()
            if self.compliance.is_competition:
                del self._sessions[eid]
                self.last_diagnostics.pop(eid, None)
        return summary

    # ================================================================== Slow-Loop StateGraph Steps
    def _head_rgb(self, norm: NormalizedRoboDojoObs) -> Optional[np.ndarray]:
        for k in ("cam_head", "head_rgb", "head"):
            if k in norm.rgb_views:
                return norm.rgb_views[k]
        return next(iter(norm.rgb_views.values()), None)

    def _wrist_rgb(self, norm: NormalizedRoboDojoObs, arm: ArmSide) -> Optional[np.ndarray]:
        for k in (f"cam_{arm}_wrist", f"{arm}_wrist_rgb", f"{arm}_wrist"):
            if k in norm.rgb_views:
                return norm.rgb_views[k]
        return None

    def _run_rgb_perception(self, sess: RoboDojoEnvSession, norm: NormalizedRoboDojoObs) -> None:
        rgb = self._head_rgb(norm)
        if rgb is None:
            return
        exclude = [ap.p_tcp for ap in norm.arms.values()]
        K = norm.camera_intrinsics.get("cam_head")
        T_wc = norm.camera_extrinsics.get("cam_head")
        res = self.perceptor.observe_head_rgb(
            rgb=rgb,
            instruction=norm.instruction or sess.instruction,
            detailed_instruction=norm.detailed_instruction,
            K=K,
            T_world_cam=T_wc,
            exclude_world_points=exclude,
        )
        if res.zones:
            sess.zones.update(res.zones)
            if sess.place_target is None:
                first_zone = next(iter(res.zones.values()))
                sess.place_target = [float(x) for x in first_zone]
        if res.objects:
            sess.memory.observe(res.objects, t=norm.timestamp_s, camera="cam_head", full_view=True)

    def _build_harness_state(self, sess: RoboDojoEnvSession, norm: NormalizedRoboDojoObs) -> HarnessState:
        sg = sess.memory.current_subgoal()
        if sg is not None:
            sg.status = "active"
            sess.active_subgoal_id = sg.subgoal_id
            if sg.target_object and sg.target_object in sess.memory.objects:
                sess.active_object_id = sg.target_object
        if sess.active_object_id not in sess.memory.objects and sess.memory.objects:
            sess.active_object_id = next(iter(sess.memory.objects))
        obj = sess.memory.objects.get(sess.active_object_id) if sess.active_object_id else None
        prompt = norm.instruction or sess.instruction
        if norm.detailed_instruction and norm.detailed_instruction not in prompt:
            prompt = f"{prompt}\n{norm.detailed_instruction}".strip()
        return HarnessState(
            task_id=f"rd_{sess.env_id}",
            task_prompt=prompt,
            run_mode=self.cfg.run_mode,
            memory=sess.memory,
            active_object_id=sess.active_object_id,
            active_subgoal_id=sess.active_subgoal_id,
            o_grasp=obj.o_grasp if obj is not None else None,
            picked_up=obj.is_held() if obj is not None else False,
            place_target=sess.place_target,
            demo_summary=sess.demo_summary,
            tried_skills=list(sess.tried_skills),
            retry_count=sess.retry_count,
            max_retries=self.cfg.orchestrator.max_retries,
            prep_steps=sess.prep_steps,
            last_skill_was_prep=sess.last_skill_was_prep,
        )

    def _run_decompose(self, sess: RoboDojoEnvSession, norm: NormalizedRoboDojoObs) -> None:
        state = self._build_harness_state(sess, norm)
        subgoals = self.decomposer.decompose(state)
        if subgoals:
            sess.memory.set_subgoals(subgoals)
            sess.memory.activate_next()
        sess.planned = True
        sess.phase_state = "PLAN" if sess.memory.current_subgoal() is not None else "TASK_END"

    def _make_ctx(self, sess: RoboDojoEnvSession, norm: NormalizedRoboDojoObs, arm: ArmSide) -> SkillContext:
        ap = norm.arms[arm]
        home_p, home_R = self.arm_harnesses[arm].fk(self.arm_harnesses[arm].home_q)
        obj = sess.memory.objects.get(sess.active_object_id) if sess.active_object_id else None
        other_arm: ArmSide = "right" if arm == "left" else "left"
        other_held = sess.memory.held_by_left if other_arm == "left" else sess.memory.held_by_right
        arm_held = sess.memory.held_by_left if arm == "left" else sess.memory.held_by_right
        return SkillContext(
            p_cur=ap.p_tcp.copy(),
            R_cur=ap.R_tcp.copy(),
            o_grasp=obj.o_grasp if obj is not None else None,
            holding=(arm_held is not None) or (obj.is_held() if obj is not None else False),
            held_object_id=arm_held or sess.memory.held_by_right or sess.memory.held_by_left,
            object_id=sess.active_object_id,
            arm=arm,
            bimanual=len(self.cfg.robodojo.arms) >= 2,
            other_arm_free=(other_held is None),
            home_p=home_p,
            home_R=home_R,
            held_object_pos=ap.p_tcp.copy() if (obj is not None and obj.is_held()) else None,
            extras={"place_target": sess.place_target},
        )

    def _plan_next_skill(self, sess: RoboDojoEnvSession, norm: NormalizedRoboDojoObs) -> None:
        if sess.memory.all_subgoals_done():
            sess.phase_state = "TASK_END"
            return
        state = self._build_harness_state(sess, norm)
        if state.o_grasp is None:
            sess.phase_state = "PERCEIVE"
            return

        sg = sess.memory.current_subgoal()
        obj = state.active_object()
        # Dynamic arm selection: if already holding active object, keep the holding arm; else pick nearest arm!
        holder = sess.memory.holder_of(sess.active_object_id)
        if holder in ("left", "right"):
            arm: ArmSide = holder  # type: ignore[assignment]
        else:
            ref_pos = (
                np.asarray(sg.destination, dtype=np.float64)
                if (sg is not None and sg.destination is not None and state.picked_up)
                else (obj.position if obj is not None else np.asarray(state.o_grasp.p_obj, dtype=np.float64))
            )
            arm = self.bimanual.select_arm(ref_pos, preference=(sg.arm if sg is not None else "auto"))
        sess.active_arm = arm

        ctx = self._make_ctx(sess, norm, arm)
        decision = self.skill_planner.plan(state, ctx)
        decision.arm = arm
        sess.active_decision = decision

        pc = self.skill_lib.check_preconditions(decision.skill_name, ctx, decision.params)
        if not pc.ok:
            sess.last_failure_type = "PRECONDITION"
            sess.failure_reason = f"Precondition violated: {pc.reason}"
            sess.phase_state = "RSI_REFLECT"
            return

        skill, _ = self.skill_lib.resolve(decision.skill_name, decision.params)
        enable_ppo = bool(self.cfg.residual_ppo.enabled and self.cfg.ablation.residual_ppo)
        ap = norm.arms[arm]
        sess.pre_obj_pos = obj.position.copy() if obj is not None else np.asarray(state.o_grasp.p_obj, dtype=np.float64)
        sess.pre_tcp_pos = ap.p_tcp.copy()
        sess.pre_tcp_rot = ap.R_tcp.copy()
        sess.peak_contact_force_n = 0.0
        sess.max_tilt_rad = 0.0
        sess.needs_verification = False
        sess.cautious_ticks = 0

        try:
            if skill.name == "grasp" and self.cfg.ablation.wrist_alignment:
                cmd = self.skill_lib.build_command(
                    decision.skill_name, decision.params, ap.p_tcp, ap.R_tcp, state.o_grasp, enable_ppo, ctx=ctx, segment="approach"
                )
                self._activate_command(sess, cmd, next_state="EXECUTE_APPROACH")
            else:
                cmd = self.skill_lib.build_command(
                    decision.skill_name, decision.params, ap.p_tcp, ap.R_tcp, state.o_grasp, enable_ppo, ctx=ctx
                )
                self._activate_command(sess, cmd, next_state="EXECUTE_SKILL")
        except Exception as exc:
            sess.last_failure_type = "PRECONDITION"
            sess.failure_reason = f"Skill build error: {exc}"
            sess.phase_state = "RSI_REFLECT"

    def _activate_command(self, sess: RoboDojoEnvSession, cmd: SkillCommand, next_state: str) -> None:
        sess.active_cmd = cmd
        sess.interpolator = SE3TrajectoryInterpolator(cmd.waypoints)
        sess.arrivals = (
            sorted([w for w in cmd.waypoints if w.check_arrival], key=lambda w: w.t_sec)
            if self.cfg.ablation.robust_ik
            else []
        )
        sess.arr_idx = 0
        sess.settle_ticks = 0
        sess.t_nom = 0.0
        sess.phase_state = next_state
        sess.reflex[sess.active_arm].reset()
        self.bimanual.solvers[sess.active_arm].reset()

    def _start_wrist_refine_and_contact(self, sess: RoboDojoEnvSession, norm: NormalizedRoboDojoObs) -> None:
        assert sess.active_decision is not None
        arm = sess.active_arm
        ap = norm.arms[arm]
        obj = sess.memory.objects.get(sess.active_object_id) if sess.active_object_id else None
        og = obj.o_grasp if obj is not None else None
        if og is None:
            sess.phase_state = "PERCEIVE"
            return

        p_prior = np.asarray(
            (sess.active_cmd.skill_params.get("p_obj") if sess.active_cmd else None) or og.p_obj,
            dtype=np.float64,
        )
        wrist_rgb = self._wrist_rgb(norm, arm)
        p_ref, _ = self.perceptor.refine_from_wrist_rgb(wrist_rgb, ap.p_tcp, ap.R_tcp, p_prior)
        exec_params = dict(sess.active_decision.params)
        exec_params["p_obj"] = [float(x) for x in p_ref]
        sess.active_decision.params = exec_params

        ctx = self._make_ctx(sess, norm, arm)
        enable_ppo = bool(self.cfg.residual_ppo.enabled and self.cfg.ablation.residual_ppo)
        cmd = self.skill_lib.build_command(
            sess.active_decision.skill_name, exec_params, ap.p_tcp, ap.R_tcp, og, enable_ppo, ctx=ctx, segment="contact"
        )
        self._activate_command(sess, cmd, next_state="EXECUTE_SKILL")

    def _start_safe_retract(self, sess: RoboDojoEnvSession, norm: NormalizedRoboDojoObs) -> None:
        arm = sess.active_arm
        ap = norm.arms[arm]
        home_p, home_R = self.arm_harnesses[arm].fk(self.arm_harnesses[arm].home_q)
        cmd = self.skill_lib.build_safe_retract(ap.p_tcp, ap.R_tcp, home_p, home_R)
        self._activate_command(sess, cmd, next_state="SAFE_RETRACT")

    def _observe_active_obj_for_verify(self, sess: RoboDojoEnvSession, norm: NormalizedRoboDojoObs, kind: str) -> Optional[np.ndarray]:
        """Pure-RGB + proprioception observation for VerifyEffect (zero ground-truth cheating)."""
        arm = sess.active_arm
        ap = norm.arms[arm]
        rgb = self._head_rgb(norm)
        if rgb is None:
            return None
        exclude = [a.p_tcp for a in norm.arms.values()]
        res = self.perceptor.observe_head_rgb(
            rgb=rgb,
            instruction=norm.instruction or sess.instruction,
            detailed_instruction=norm.detailed_instruction,
            K=norm.camera_intrinsics.get("cam_head"),
            T_world_cam=norm.camera_extrinsics.get("cam_head"),
            exclude_world_points=exclude,
        )
        active_obj = sess.memory.objects.get(sess.active_object_id) if sess.active_object_id else None
        ref_pos = sess.pre_obj_pos if sess.pre_obj_pos is not None else (active_obj.position if active_obj else None)

        if kind == "grasp_lift":
            # Check if an object matching the pre-grasp spot is STILL sitting unmoved on the table
            if ref_pos is not None:
                for _, og in res.objects:
                    p = np.asarray(og.p_obj, dtype=np.float64)
                    if float(np.linalg.norm(p[:2] - ref_pos[:2])) < 0.025:
                        return p  # still on the table -> rise ≈ 0 -> grasp FAILURE!
            # Object disappeared from tabletop grasp spot: check if wrist RGB or clamped contact confirms hold
            wrist_rgb = self._wrist_rgb(norm, arm)
            wrist_confirms = False
            if wrist_rgb is not None:
                p_ref, _ = self.perceptor.refine_from_wrist_rgb(wrist_rgb, ap.p_tcp, ap.R_tcp, ap.p_tcp)
                wrist_confirms = float(np.linalg.norm(p_ref[:2] - ap.p_tcp[:2])) < 0.035
            # If the gripper actually closed (target < 0.65) and lifted above pre_obj_pos while object left table
            if (ap.grip_target < 0.65) and (ap.contact.descriptor.normal_force_total >= EffectVerifier.CONTACT_MIN_N or wrist_confirms):
                return ap.p_tcp.copy()
            return ref_pos.copy() if ref_pos is not None else None

        # For placed_in_region / displaced / aligned / inserted: match closest detected object from RGB!
        if not res.objects:
            # If object is held during align / held_displaced, TCP carries it
            if kind in ("aligned", "held_displaced") and ap.grip_target < 0.65:
                return ap.p_tcp.copy()
            return None
        target_label = active_obj.label if active_obj is not None else ""
        candidates = [og for lbl, og in res.objects if (not target_label or lbl == target_label)] or [og for _, og in res.objects]
        anchor = (
            np.asarray(sess.active_decision.params.get("p_dst", ref_pos), dtype=np.float64)
            if (kind == "placed_in_region" and sess.active_decision is not None and "p_dst" in sess.active_decision.params)
            else (ap.p_tcp if kind in ("aligned", "held_displaced") else (ref_pos if ref_pos is not None else ap.p_tcp))
        )
        best = min(candidates, key=lambda og: float(np.linalg.norm(np.asarray(og.p_obj)[:2] - anchor[:2])))
        return np.asarray(best.p_obj, dtype=np.float64)

    def _run_verify(self, sess: RoboDojoEnvSession, norm: NormalizedRoboDojoObs) -> None:
        if sess.active_decision is None:
            sess.phase_state = "PLAN"
            return
        name = sess.active_decision.skill_name
        params = dict(sess.active_decision.params)
        post = self.skill_lib.postconditions(name, params)
        kind = post.get("type", "none")

        # Two-frame non-blocking settle for stability checks (place / insert)
        if kind in ("placed_in_region", "inserted"):
            if sess.verify_settle_ticks == 0:
                sess.verify_obs_first = self._observe_active_obj_for_verify(sess, norm, kind)
                sess.verify_settle_ticks = 1
                return
            if sess.verify_settle_ticks < 3:
                sess.verify_settle_ticks += 1
                return
            o1 = sess.verify_obs_first
            o2 = self._observe_active_obj_for_verify(sess, norm, kind)
            obs_seq = [o1, o2]
            obs_idx = [0]

            def _obs_fn() -> Optional[np.ndarray]:
                i = obs_idx[0]
                obs_idx[0] += 1
                return obs_seq[min(i, len(obs_seq) - 1)]
        else:
            cached = self._observe_active_obj_for_verify(sess, norm, kind)

            def _obs_fn() -> Optional[np.ndarray]:
                return cached

        arm = sess.active_arm
        ap = norm.arms[arm]
        other_arm: ArmSide = "right" if arm == "left" else "left"
        home_p, _ = self.arm_harnesses[arm].fk(self.arm_harnesses[arm].home_q)
        obj = sess.memory.objects.get(sess.active_object_id) if sess.active_object_id else None
        ev = sess.last_event or ExecutionEvent(
            cmd_id=sess.active_cmd.cmd_id if sess.active_cmd else -1,
            status=ExecutionStatus.SUCCESS,
            metrics={
                "peak_normal_force_n": sess.peak_contact_force_n,
                "max_tilt_rad": sess.max_tilt_rad,
                "needs_verification": sess.needs_verification,
                "cautious_ticks": sess.cautious_ticks,
            },
        )
        inp = VerifyInputs(
            skill_name=name,
            postcondition=post,
            event=ev,
            pre_obj_pos=sess.pre_obj_pos,
            tcp_pos=ap.p_tcp,
            observe=_obs_fn,
            settle=lambda _s: None,
            contact_force_n=float(ap.contact.descriptor.normal_force_total),
            home_pos=home_p,
            object_height_m=float(obj.o_grasp.dims[2]) if obj is not None else 0.045,
            pre_tcp_pos=sess.pre_tcp_pos,
            pre_tcp_rot=sess.pre_tcp_rot,
            tcp_rot=ap.R_tcp,
            peak_contact_force_n=float(sess.peak_contact_force_n),
            max_tilt_rad=float(sess.max_tilt_rad),
            extras={"receiver_contact_n": float(norm.arms[other_arm].contact.descriptor.normal_force_total)},
        )
        rec = self.verifier.verify(inp, object_id=sess.active_object_id)
        sess.last_verify = rec
        sess.verify_settle_ticks = 0
        sess.verify_obs_first = None

        skill, merged = self.skill_lib.resolve(name, params)
        oid = sess.active_object_id
        obs_pos = rec.evidence.get("obs")

        if rec.outcome == "SUCCESS":
            sess.reobserve_count = 0
            is_prep = self.skill_lib.is_preparatory(name, params)
            sess.last_skill_was_prep = is_prep
            if obs_pos is not None and oid in sess.memory.objects:
                entry = sess.memory.objects[oid]
                entry.o_grasp = entry.o_grasp.model_copy(update={"p_obj": [float(x) for x in obs_pos]})
                entry.last_seen_step = sess.memory.step
            if is_prep:
                sess.prep_steps += 1
                sess.phase_state = "PERCEIVE"
                return
            if skill.name in _GRASP_CANON:
                sess.memory.set_held(oid, arm)
            elif skill.name in _RELEASE_CANON:
                sess.memory.release(oid, new_pos=obs_pos, placed=True)
            sg = sess.memory.current_subgoal()
            if sg is not None and self._satisfies(sg.skill_hint, skill.name):
                sess.memory.complete_subgoal(sg.subgoal_id)
                sess.local_fix_count = 0
                sess.active_subgoal_id = None
            if sess.memory.all_subgoals_done():
                sess.phase_state = "TASK_END"
            else:
                sess.phase_state = "PLAN" if sess.memory.anything_held() else "PERCEIVE"
        elif rec.outcome == "PARTIAL" and sess.local_fix_count < self.cfg.verify.max_local_corrections:
            sess.local_fix_count += 1
            if skill.name in _GRASP_CANON:
                fix = dict(merged)
                off = list(fix.get("offset", [0.0, 0.0, 0.0]))
                off[2] = float(off[2]) - 0.005
                fix["offset"] = off
                fix["f_nom"] = float(min(0.85, float(fix.get("f_nom", 0.48)) + 0.1))
                fix["release_first"] = True
                sess.active_decision = SkillDecision(
                    skill_name="regrasp", params=fix, rationale=f"LocalCorrect: {rec.reason}",
                    object_id=oid, subgoal_id=sess.active_subgoal_id, arm=arm,
                )
                ctx = self._make_ctx(sess, norm, arm)
                og = sess.memory.objects[oid].o_grasp if (oid and oid in sess.memory.objects) else None
                if og is not None:
                    cmd = self.skill_lib.build_command(
                        "regrasp", fix, ap.p_tcp, ap.R_tcp, og,
                        bool(self.cfg.residual_ppo.enabled and self.cfg.ablation.residual_ppo), ctx=ctx,
                    )
                    self._activate_command(sess, cmd, next_state="EXECUTE_SKILL")
                    return
            elif skill.name in _RELEASE_CANON:
                sess.memory.release(oid, new_pos=obs_pos, placed=False)
            sess.phase_state = "PERCEIVE"
        elif rec.outcome == "UNCERTAIN" and sess.reobserve_count < self.cfg.verify.max_reobserve:
            sess.reobserve_count += 1
            self._run_rgb_perception(sess, norm)
            # Re-verify on the next tick with fresh RGB
            sess.phase_state = "VERIFY"
        else:
            sess.last_failure_type = sess.last_failure_type or ("PLACE_MISS" if skill.name in _RELEASE_CANON else "VERIFY_FAILED")
            sess.failure_reason = sess.failure_reason or f"VerifyEffect: {rec.reason}"
            self._start_safe_retract(sess, norm)

    def _run_rsi_reflect(self, sess: RoboDojoEnvSession) -> None:
        ft = sess.last_failure_type or "MISS_GRASP"
        if sess.active_decision is not None:
            name = sess.active_decision.skill_name
            params = sess.active_decision.params
            sig = FailureRecord.signature(name, params)
            sess.tried_skills.append(
                FailedAttempt(
                    skill_name=name,
                    params=params,
                    failure_type=ft if ft in ("MISS_GRASP", "SLIP_DROP", "TIMEOUT", "COLLISION", "IK_INFEASIBLE", "CONTACT_ANOMALY", "VERIFY_FAILED", "PLACE_MISS", "PRECONDITION", "UNCERTAIN") else "VERIFY_FAILED",  # type: ignore[arg-type]
                    peak_surprise=sess.reflex[sess.active_arm].peak_surprise,
                    message=sess.failure_reason or "",
                    object_id=sess.active_object_id,
                    phase="execute",
                    params_signature=sig,
                )
            )
            sess.memory.record_failure(
                FailureRecord(
                    object_id=sess.active_object_id,
                    phase="execute",
                    skill_name=name,
                    params_signature=sig,
                    params={k: v for k, v in params.items() if isinstance(v, (int, float, str, bool, list))},
                    failure_type=ft,
                    reason=sess.failure_reason or "",
                    peak_surprise=sess.reflex[sess.active_arm].peak_surprise,
                )
            )
        sg = sess.memory.current_subgoal()
        if sg is not None:
            sg.attempts += 1
        sess.retry_count += 1
        sess.local_fix_count = 0
        sess.reobserve_count = 0
        sess.last_failure_type = None
        sess.failure_reason = None
        if sess.retry_count >= self.cfg.orchestrator.max_retries or not self.cfg.ablation.rsi:
            sess.phase_state = "DONE"
        else:
            sess.phase_state = "PERCEIVE"

    @staticmethod
    def _satisfies(hint: str, canon: str) -> bool:
        if hint == "grasp":
            return canon in _GRASP_CANON
        if hint == "place":
            return canon in ("place", "release")
        return hint == canon

    # ================================================================== Fast-Loop Control Tick
    def _step_single_tick(
        self, sess: RoboDojoEnvSession
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, str]]:
        assert sess.last_obs is not None
        norm = sess.last_obs
        dt = 1.0 / max(float(self.cfg.robodojo.control_hz), 1.0)
        safety = self.cfg.fast_loop.safety
        ik_cfg = self.cfg.ik
        max_disp = np.array(
            [
                safety.d_max_dp_m, safety.d_max_dp_m, safety.d_max_dp_m,
                safety.d_max_domega_rad, safety.d_max_domega_rad, safety.d_max_domega_rad,
                safety.d_max_dgrip, safety.d_max_dforce,
            ],
            dtype=np.float64,
        )

        # Advance discrete StateGraph transitions until we have an active trajectory or terminal hold
        for _ in range(4):
            if sess.phase_state == "PERCEIVE":
                self._run_rgb_perception(sess, norm)
                if sess.memory.objects:
                    sess.phase_state = "DECOMPOSE" if not sess.planned else "PLAN"
                else:
                    break
            elif sess.phase_state == "DECOMPOSE":
                self._run_decompose(sess, norm)
            elif sess.phase_state == "PLAN":
                self._plan_next_skill(sess, norm)
            elif sess.phase_state == "WRIST_REFINE":
                self._start_wrist_refine_and_contact(sess, norm)
            elif sess.phase_state == "VERIFY":
                self._run_verify(sess, norm)
                if sess.phase_state == "VERIFY":
                    break  # waiting for settle ticks or re-observe
            elif sess.phase_state == "RSI_REFLECT":
                self._run_rsi_reflect(sess)
            elif sess.phase_state == "TASK_END":
                arm = sess.active_arm
                home_p, _ = self.arm_harnesses[arm].fk(self.arm_harnesses[arm].home_q)
                at_home = float(np.linalg.norm(norm.arms[arm].p_tcp - home_p)) < 0.04
                if self.cfg.verify.require_home_at_end and not at_home and not sess.memory.anything_held():
                    ctx = self._make_ctx(sess, norm, arm)
                    dummy_og = GraspObjectState(
                        p_obj=home_p.tolist(), dims=[0.05, 0.05, 0.05], main_axis=[1, 0, 0],
                        shape_id=2, stiffness=0.5, weight_level=0.2, friction_prior=0.5, confidence=1.0,
                    )
                    cmd = self.skill_lib.build_command("return_home", {}, norm.arms[arm].p_tcp, norm.arms[arm].R_tcp, dummy_og, False, ctx=ctx)
                    self._activate_command(sess, cmd, next_state="EXECUTE_HOME")
                    break
                st = self._build_harness_state(sess, norm)
                rec = task_end_check(st, at_home=at_home, require_home=self.cfg.verify.require_home_at_end)
                sess.last_verify = rec
                sess.task_complete = rec.outcome == "SUCCESS"
                sess.phase_state = "DONE"
                break
            else:
                break

        joint_targets: Dict[str, np.ndarray] = {}
        gripper_targets: Dict[str, float] = {}
        diag_gates: Dict[str, str] = {arm: GateMode.STABLE.value for arm in self.cfg.robodojo.arms}
        q_left_now = norm.arms["left"].q.copy()
        q_right_now = norm.arms["right"].q.copy()

        # Default hold for inactive arms (or when waiting/done)
        for arm in self.cfg.robodojo.arms:
            prev_q_t, prev_g_t = sess.last_targets.get(arm, (norm.arms[arm].q.copy(), sess.target_grip.get(arm, 1.0)))
            joint_targets[arm] = prev_q_t.copy()
            gripper_targets[arm] = float(np.clip(prev_g_t, 0.0, 1.0))

        # Execute active trajectory tick on active_arm
        if sess.phase_state in ("EXECUTE_APPROACH", "EXECUTE_SKILL", "SAFE_RETRACT", "EXECUTE_HOME") and sess.interpolator is not None and sess.active_cmd is not None:
            arm = sess.active_arm
            ap = norm.arms[arm]
            target = sess.interpolator.sample(sess.t_nom)
            p_nom = target.position.copy()
            R_nom = target.rotation.copy()
            grip_nom_norm = float(np.clip(target.grip_width, 0.0, 1.0))

            p_prev = sess.prev_p_des.get(arm, p_nom)
            R_prev = sess.prev_R_des.get(arm, R_nom)
            nom_delta = np.concatenate([p_nom - p_prev, log_so3(R_nom @ R_prev.T)]).astype(np.float32)
            sess.prev_p_des[arm] = p_nom.copy()
            sess.prev_R_des[arm] = R_nom.copy()

            # Track physical metrics for VerifyEffect (press force / pour tilt)
            sess.peak_contact_force_n = max(sess.peak_contact_force_n, float(ap.contact.descriptor.normal_force_total))
            if sess.pre_tcp_rot is not None:
                tilt_ang = float(np.linalg.norm(log_so3(ap.R_tcp @ sess.pre_tcp_rot.T)))
                sess.max_tilt_rad = max(sess.max_tilt_rad, tilt_ang)

            mask = ap.contact.channel_mask * np.asarray(self.cfg.residual_ppo.applied_action_mask, dtype=np.float32)
            cmd_tick = SkillCommand(
                cmd_id=sess.active_cmd.cmd_id,
                skill_name=sess.active_cmd.skill_name,
                waypoints=sess.active_cmd.waypoints,
                o_grasp_compact=sess.active_cmd.o_grasp_compact,
                target_obj_pos=sess.active_cmd.target_obj_pos,
                enable_ppo_residual=bool(
                    sess.active_cmd.enable_ppo_residual and self.cfg.residual_ppo.enabled and self.cfg.ablation.residual_ppo
                ),
                action_mask=mask,
            )
            dummy_tac = TactileFrame(
                timestamp_s=norm.timestamp_s,
                pads=np.zeros((2, 1, 3), dtype=np.float32),
                pad_coords=np.zeros((1, 2), dtype=np.float32),
            )
            fb = RobotFeedback(
                timestamp_s=norm.timestamp_s,
                q=ap.q,
                dq=ap.dq,
                tau=np.zeros_like(ap.q),
                grip_pos=float(np.clip(ap.grip_pos, 0.0, 1.0)),
                grip_vel=0.0,
                tactile=dummy_tac,
            )
            snap = sess.reflex[arm].step(
                cmd=cmd_tick,
                p_tcp=ap.p_tcp,
                R_tcp=ap.R_tcp,
                fb=fb,
                desc=ap.contact.descriptor,
                nom_delta=nom_delta,
                phase_encoding=target.phase_encoding,
                explore_ppo=False,
                phase=target.phase,
            )
            diag_gates[arm] = snap.gate_mode

            # Enforce GateMode.ABORT -> immediate preemption into SafeRetract -> RSI!
            if snap.gate_mode == GateMode.ABORT.value and sess.phase_state in ("EXECUTE_APPROACH", "EXECUTE_SKILL"):
                sess.last_failure_type = "CONTACT_ANOMALY"
                sess.failure_reason = f"GateMode.ABORT (surprise={snap.surprise:.1f}, Fn={ap.contact.descriptor.normal_force_total:.1f}N)"
                sess.last_event = ExecutionEvent(
                    cmd_id=sess.active_cmd.cmd_id,
                    status=ExecutionStatus.SOFT_FAIL,
                    failure_type=FailureType.CONTACT_ANOMALY,
                    peak_surprise=snap.surprise,
                    message=sess.failure_reason,
                )
                joint_targets[arm] = ap.q.copy()
                gripper_targets[arm] = float(np.clip(ap.grip_pos, 0.0, 1.0))
                self._start_safe_retract(sess, norm)
            else:
                eff_mask = (snap.action_mask if snap.action_mask is not None else mask).astype(np.float64)
                dw = safety.beta * snap.gate_scale * max_disp * eff_mask * snap.delta_a.astype(np.float64)
                p_des = p_nom + dw[0:3]
                R_des = exp_so3(dw[3:6]) @ R_nom
                grip_des_norm = float(np.clip(grip_nom_norm + dw[6], 0.0, 1.0))

                # Cross-arm CBF Diff-IK QP (enforces self-collision + cross-arm clearance + table fence!)
                ctrl: ControlOutput = self.bimanual.step_diff_ik(
                    arm=arm,
                    p_des=p_des,
                    R_des=R_des,
                    grip_des=grip_des_norm,
                    q_left=q_left_now,
                    q_right=q_right_now,
                    dt_rt=dt,
                    normal_force_n=ap.contact.descriptor.normal_force_total,
                )
                if ctrl.ok:
                    q_l_cand = ctrl.q_des if arm == "left" else q_left_now
                    q_r_cand = ctrl.q_des if arm == "right" else q_right_now
                    cross_clear, _ = self.bimanual.min_cross_arm_clearance(q_l_cand, q_r_cand)
                    q_des = ctrl.q_des if cross_clear >= 0.0 else ap.q.copy()
                else:
                    q_des = ap.q.copy()

                joint_targets[arm] = q_des
                gripper_targets[arm] = grip_des_norm
                sess.target_grip[arm] = grip_des_norm

                # Advance nominal clock (CAUTIOUS dilates time_scale; arrival checks hold until within tol)
                step_dt = dt * (snap.time_scale if snap.gate_mode == GateMode.CAUTIOUS.value else 1.0)
                if snap.gate_mode == GateMode.CAUTIOUS.value:
                    sess.cautious_ticks += 1
                    sess.needs_verification = True

                arr_failed = False
                if sess.arr_idx < len(sess.arrivals) and sess.t_nom + step_dt >= sess.arrivals[sess.arr_idx].t_sec:
                    wp = sess.arrivals[sess.arr_idx]
                    p_act_next, _ = self.arm_harnesses[arm].fk(q_des)
                    err = float(np.linalg.norm(p_act_next - (wp.position + dw[0:3])))
                    tol = ik_cfg.arrival_tol_m if wp.phase in ("grasp", "push") else ik_cfg.arrival_tol_coarse_m
                    if err <= tol:
                        sess.arr_idx += 1
                        sess.settle_ticks = 0
                        sess.t_nom += step_dt
                    else:
                        sess.t_nom = wp.t_sec
                        sess.settle_ticks += 1
                        max_settle = max(4, int(ik_cfg.arrival_settle_s * self.cfg.robodojo.control_hz))
                        if sess.settle_ticks > max_settle:
                            arr_failed = True
                            sess.last_failure_type = "IK_INFEASIBLE"
                            sess.failure_reason = f"Arrival failed at '{wp.phase}': err={err*1000:.1f}mm > {tol*1000:.1f}mm"
                            sess.last_event = ExecutionEvent(
                                cmd_id=sess.active_cmd.cmd_id,
                                status=ExecutionStatus.SOFT_FAIL,
                                failure_type=FailureType.IK_INFEASIBLE,
                                message=sess.failure_reason,
                            )
                            self._start_safe_retract(sess, norm)
                else:
                    sess.t_nom += step_dt

                # NEVER exit early while an arrival checkpoint (including the final waypoint) is still pending!
                if not arr_failed and target.finished and sess.arr_idx >= len(sess.arrivals):
                    if sess.phase_state == "EXECUTE_APPROACH":
                        sess.phase_state = "WRIST_REFINE"
                    elif sess.phase_state == "EXECUTE_SKILL":
                        sess.last_event = ExecutionEvent(
                            cmd_id=sess.active_cmd.cmd_id,
                            status=ExecutionStatus.SUCCESS,
                            failure_type=FailureType.NONE,
                            peak_surprise=sess.reflex[arm].peak_surprise,
                            metrics={
                                "peak_normal_force_n": sess.peak_contact_force_n,
                                "max_tilt_rad": sess.max_tilt_rad,
                                "needs_verification": sess.needs_verification,
                                "cautious_ticks": sess.cautious_ticks,
                            },
                        )
                        sess.phase_state = "VERIFY"
                    elif sess.phase_state == "SAFE_RETRACT":
                        for oid in (sess.memory.held_by_left, sess.memory.held_by_right):
                            if oid is not None:
                                sess.memory.release(oid, placed=False)
                        sess.phase_state = "RSI_REFLECT"
                    elif sess.phase_state == "EXECUTE_HOME":
                        sess.phase_state = "TASK_END"

        for arm in self.cfg.robodojo.arms:
            sess.last_targets[arm] = (joint_targets[arm].copy(), gripper_targets[arm])
        return joint_targets, gripper_targets, diag_gates

    def _record_diag(self, sess: RoboDojoEnvSession, diag_gates: Dict[str, str]) -> None:
        self.last_diagnostics[sess.env_id] = {
            "phase_state": sess.phase_state,
            "active_arm": sess.active_arm,
            "active_skill": sess.active_decision.skill_name if sess.active_decision else None,
            "gate_modes": dict(diag_gates),
            "channel_mask": {
                arm: sess.last_obs.arms[arm].contact.channel_mask.tolist()
                for arm in self.cfg.robodojo.arms
            } if sess.last_obs is not None else {},
            "progress": sess.memory.progress(),
            "task_complete": sess.task_complete,
            "retry_count": sess.retry_count,
        }
