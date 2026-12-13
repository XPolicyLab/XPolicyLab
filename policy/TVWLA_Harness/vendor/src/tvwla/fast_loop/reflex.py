"""50 Hz Mini-TWM + ORL/PPO reflex inference engine and trajectory rollout recorder (v6.5 gated + masked)."""

from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional

import numpy as np
import torch

from tvwla.config import TVWLAConfig
from tvwla.math_utils.lie import log_so3
from tvwla.schemas.ipc import ExecutionStatus, SkillCommand
from tvwla.schemas.robot import ContactMode, RobotFeedback, TactileDescriptor
from tvwla.tactile.episode_buffer import EpisodeBuffer, EpisodeTrace
from tvwla.tactile.gating import GateDecision, GateMode, ResidualAuthorityGate
from tvwla.tactile.mini_twm import MiniTWM
from tvwla.tactile.residual_ppo import ResidualPPOPolicy, build_ppo_observation, compute_tactile_reward


@dataclass(frozen=True)
class ReflexSnapshot:
    surprise: float
    slip_prob: float
    delta_a: np.ndarray  # (8,) raw policy action in [-1, 1]
    gate_scale: float = 1.0
    gate_mode: str = GateMode.STABLE.value
    action_mask: Optional[np.ndarray] = None  # (8,) dims executed by this embodiment path
    time_scale: float = 1.0
    confidence: float = 1.0


class TactileReflexEngine:
    """Runs causal 50 Hz Mini-TWM surprise + confidence gate + ORL/PPO residual inference and records traces."""

    def __init__(
        self,
        cfg: TVWLAConfig,
        twm: MiniTWM,
        ppo: ResidualPPOPolicy,
        weight_lock: threading.Lock,
    ) -> None:
        self.cfg = cfg
        self.twm = twm
        self.ppo = ppo
        self._weight_lock = weight_lock
        self.gate = ResidualAuthorityGate(
            cfg.gating,
            soft_force_n=cfg.fast_loop.safety.soft_force_limit_n,
            hard_force_n=cfg.fast_loop.safety.hard_force_limit_n,
        )
        self.reset()

    def reset(self) -> None:
        k = self.cfg.tactile_world_model.history_steps
        self._x_hist: Deque[np.ndarray] = deque(maxlen=k)
        self._c_hat_prev: Optional[np.ndarray] = None
        self._logvar_prev: Optional[np.ndarray] = None
        self.peak_surprise: float = 0.0
        self.max_slip_prob: float = 0.0
        self.mode_counts = {m.value: 0 for m in GateMode}
        self.gate.reset()
        self._rec_x: List[np.ndarray] = []
        self._rec_c: List[np.ndarray] = []
        self._rec_slip: List[float] = []
        self._rec_obs: List[np.ndarray] = []
        self._rec_act: List[np.ndarray] = []
        self._rec_lp: List[float] = []
        self._rec_val: List[float] = []
        self._rec_rew: List[float] = []
        self._rec_done: List[float] = []
        self._rec_mask: List[np.ndarray] = []
        self._rec_applied: List[np.ndarray] = []
        self._rec_gate: List[float] = []
        self._pending_rec: Optional[tuple[np.ndarray, float, np.ndarray]] = None

    def _executed_mask(self, cmd: SkillCommand) -> np.ndarray:
        m = np.asarray(self.cfg.residual_ppo.applied_action_mask, dtype=np.float32)
        if cmd.action_mask is not None:
            m = m * np.asarray(cmd.action_mask, dtype=np.float32)
        return m

    def step(
        self,
        cmd: SkillCommand,
        p_tcp: np.ndarray,
        R_tcp: np.ndarray,
        fb: RobotFeedback,
        desc: TactileDescriptor,
        nom_delta: np.ndarray,
        phase_encoding: np.ndarray,
        explore_ppo: bool,
        phase: str = "grasp",
    ) -> ReflexSnapshot:
        rel_p = p_tcp - cmd.target_obj_pos
        rel_w = log_so3(R_tcp)
        x_t = np.concatenate(
            [
                rel_p.astype(np.float32),
                rel_w.astype(np.float32),
                np.array([fb.grip_pos, fb.grip_vel], dtype=np.float32),
                desc.vector,
                cmd.o_grasp_compact.astype(np.float32),
                nom_delta,
            ]
        )
        self._x_hist.append(x_t)
        use_twm = self.cfg.ablation.mini_twm
        ppo_on = bool(cmd.enable_ppo_residual and self.cfg.residual_ppo.enabled and self.cfg.ablation.residual_ppo)

        # Causal tactile surprise against t-1 one-step-ahead prediction
        s_t = MiniTWM.compute_surprise(desc.vector, self._c_hat_prev, self._logvar_prev) if use_twm else 0.0
        self.peak_surprise = max(self.peak_surprise, s_t)

        k = self.cfg.tactile_world_model.history_steps
        mask = self._executed_mask(cmd) if ppo_on else np.zeros(8, dtype=np.float32)
        with self._weight_lock, torch.no_grad():
            if use_twm:
                seq = list(self._x_hist)
                while len(seq) < k:
                    seq.insert(0, seq[0])
                x_tensor = torch.from_numpy(np.asarray(seq, dtype=np.float32)).unsqueeze(0)
                twm_out = self.twm(x_tensor)
                h_np = twm_out.hidden_last.squeeze(0).cpu().numpy()
                p_slip = float(twm_out.slip_prob.item())
                next_c_hat = twm_out.c_mean[0, 0].cpu().numpy()
                next_logvar = twm_out.c_log_var[0, 0].cpu().numpy()
            else:
                h_np = np.zeros(self.cfg.tactile_world_model.gru_hidden_dim, dtype=np.float32)
                p_slip, next_c_hat, next_logvar = 0.0, None, None

            mean_lv = float(np.mean(self._logvar_prev)) if self._logvar_prev is not None else 0.0
            if self.cfg.gating.enabled and self.cfg.ablation.confidence_gating:
                gate: GateDecision = self.gate.decide(phase, s_t, p_slip, mean_lv, desc.normal_force_total, enabled=ppo_on)
            else:
                legacy = self.twm.surprise_envelope(s_t) if ppo_on else 0.0
                gate = GateDecision(legacy, GateMode.STABLE, 1.0, 1.0, legacy)

            obs_ppo = build_ppo_observation(
                h_twm=h_np,
                c_obs=desc.vector,
                c_hat_prev=self._c_hat_prev,
                surprise=s_t,
                slip_prob=p_slip,
                phase_encoding=phase_encoding,
            )
            if ppo_on:
                delta_a, log_prob, val = self.ppo.act(obs_ppo, deterministic=not explore_ppo, mask=mask)
            else:
                delta_a = np.zeros(8, dtype=np.float32)
                log_prob, val = 0.0, 0.0

        self.max_slip_prob = max(self.max_slip_prob, p_slip)
        self._c_hat_prev, self._logvar_prev = next_c_hat, next_logvar
        self.mode_counts[gate.mode.value] = self.mode_counts.get(gate.mode.value, 0) + 1

        self._pending_rec = None
        if ppo_on:
            # P1-11: Record step initially UNEXECUTED (zeros mask/applied/gate) until runtime confirms
            # Diff-IK QP + SafetyGuard accepted and applied the command!
            intended_applied = (gate.scale * mask * delta_a).astype(np.float32)
            slip_lbl = 1.0 if desc.mode == ContactMode.SLIP_TRANSITION else 0.0
            rew = compute_tactile_reward(
                desc=desc,
                action=np.zeros_like(intended_applied),
                lifted=fb.object_lifted,
                weights=self.cfg.residual_ppo.reward_weights,
                safe_force_n=self.cfg.fast_loop.safety.soft_force_limit_n,
            )
            self._rec_x.append(x_t)
            self._rec_c.append(desc.vector.copy())
            self._rec_slip.append(slip_lbl)
            self._rec_obs.append(obs_ppo)
            self._rec_act.append(delta_a.copy())
            self._rec_lp.append(log_prob)
            self._rec_val.append(val)
            self._rec_rew.append(rew)
            self._rec_done.append(0.0)
            self._rec_mask.append(np.zeros(8, dtype=np.float32))
            self._rec_applied.append(np.zeros(8, dtype=np.float32))
            self._rec_gate.append(0.0)
            self._pending_rec = (mask.copy(), float(gate.scale), intended_applied)

        return ReflexSnapshot(
            surprise=s_t,
            slip_prob=p_slip,
            delta_a=delta_a,
            gate_scale=float(gate.scale),
            gate_mode=gate.mode.value,
            action_mask=mask,
            time_scale=float(gate.time_scale),
            confidence=float(gate.g_confidence),
        )

    def confirm_last_execution(self, executed: bool, applied_residual: Optional[np.ndarray] = None) -> None:
        """Confirm (or reject) whether the most recent PPO tick actually passed QP + SafetyGuard."""
        if self._pending_rec is None or not self._rec_mask:
            return
        mask, gate_scale, default_applied = self._pending_rec
        self._pending_rec = None
        if executed:
            eff_applied = (
                np.asarray(applied_residual, dtype=np.float32).reshape(8)
                if applied_residual is not None
                else default_applied
            )
            self._rec_mask[-1] = mask
            self._rec_gate[-1] = gate_scale
            self._rec_applied[-1] = eff_applied
            # Adjust action L2 penalty on the confirmed applied residual
            l2 = float(np.sum(eff_applied * eff_applied))
            self._rec_rew[-1] -= 0.05 * self.cfg.residual_ppo.reward_weights.action_l2 * l2
        else:
            self._rec_mask[-1] = np.zeros(8, dtype=np.float32)
            self._rec_gate[-1] = 0.0
            self._rec_applied[-1] = np.zeros(8, dtype=np.float32)

    def build_trace(
        self,
        cmd: SkillCommand,
        status: ExecutionStatus,
        apply_terminal_bonus: bool = True,
    ) -> Optional[EpisodeTrace]:
        """Construct an EpisodeTrace from recorded ticks (optionally deferring terminal reward to VerifyEffect)."""
        if not (cmd.enable_ppo_residual and self._rec_x):
            return None
        dones = list(self._rec_done)
        rews = list(self._rec_rew)
        dones[-1] = 1.0
        if apply_terminal_bonus:
            if status == ExecutionStatus.SUCCESS:
                rews[-1] += 2.5
            elif status in (ExecutionStatus.SOFT_FAIL, ExecutionStatus.HARD_STOP):
                rews[-1] -= 1.5

        return EpisodeTrace(
            episode_id=f"ep_{cmd.cmd_id}_{uuid.uuid4().hex[:6]}",
            skill_name=cmd.skill_name,
            success=(status == ExecutionStatus.SUCCESS),
            x_twm=np.asarray(self._rec_x, dtype=np.float32),
            c_obs=np.asarray(self._rec_c, dtype=np.float32),
            slip_labels=np.asarray(self._rec_slip, dtype=np.float32),
            obs_ppo=np.asarray(self._rec_obs, dtype=np.float32),
            actions=np.asarray(self._rec_act, dtype=np.float32),
            log_probs=np.asarray(self._rec_lp, dtype=np.float32),
            values=np.asarray(self._rec_val, dtype=np.float32),
            rewards=np.asarray(rews, dtype=np.float32),
            dones=np.asarray(dones, dtype=np.float32),
            action_masks=np.asarray(self._rec_mask, dtype=np.float32),
            applied_actions=np.asarray(self._rec_applied, dtype=np.float32),
            gate_scales=np.asarray(self._rec_gate, dtype=np.float32),
            outcome=status.value,
        )

    def flush_to_buffer(
        self, cmd: SkillCommand, status: ExecutionStatus, buffer: EpisodeBuffer, persist: bool = True
    ) -> Optional[str]:
        trace = self.build_trace(cmd, status, apply_terminal_bonus=True)
        if trace is None:
            return None
        saved = buffer.add(trace, persist=persist)
        return str(saved) if saved else None
