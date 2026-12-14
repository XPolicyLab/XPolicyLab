"""TVWLA-Harness v9.0 — Pretrained 5B Wan-DynamicMoT World-Action Engine Wrapper.

Integrates the Apache-2.0 5B DynamicMoT World-Action backbone (`wan_wam_runtime/`,
`open-gigaai/GigaBrain-0.8-WAM-RoboDojo-Sim`) as the Dual-Mode WAM Skill Engine
(`wam_memory` & `wam_flash`) inside TVWLA-Harness v9.0:
  1. Gap-Free 25 Hz Causal `HistoryWindow` Maintenance:
     - Appends every native simulator control step (`0, 1, 2, ...`) into the episode-anchored
       `HistoryWindow` (`episode_first` + 8 causal frames at `stride=25`), even across Slow-Loop
       VLM planning pauses, `observe_wait`, or `return_home` geometric phases.
  2. Dual Agent-Callable WAM Modes (`wam_memory` vs `wam_flash` RSI Recovery):
     - `wam_memory`: Coherence-guided 4-sample flow trajectory execution anchored to the full
       causal history from frame 0 (`seed = base_seed`).
     - `wam_flash`: Invoked on `VerifyEffect` / `RSI` stall recovery — flushes stale buffered
       actions and `previous_tail` coherence lock-in, resets `ContactLatch`, and shifts the
       flow-matching noise seed (`base_seed + rsi_branch * 31337`) to sample a fresh multi-modal
       manipulation trajectory branch from live 3-camera RGB.
  3. Tactile- & CBF-Guided Best-of-K Flow Chunk Selection + 25 Hz `ContactLatch` & `PolicyIK`:
     - Scores the `K = 4` candidate 32-step `EEF20` flow chunks by combining WAM temporal
       coherence / medoid consensus with cross-arm 3D EEF collision clearance and `463,634`-param
       `Mini-TWM` mid-air slip-drop penalties (zero distribution shift on collision-free chunks).
     - Applies 25 Hz `ContactLatch` + `Residual PPO` slip reinforcement + range-limited `PolicyIK`
       (`max_step = 0.2 rad`, self- & table-collision checked).
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import os
import sys
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from tvwla.robodojo.kinematics_and_cameras import HOME_Q, TABLE_Z


def resolve_wan_wam_runtime_root(explicit: Optional[str | Path] = None) -> Optional[Path]:
    """Locate `wan_wam_runtime/` containing Apache-2.0 `src/wan` & `src/world_action_model`."""
    cands: List[Path] = []
    if explicit:
        cands.append(Path(explicit).expanduser())
    env_p = os.environ.get("TVWLA_WAN_WAM_RUNTIME")
    if env_p:
        cands.append(Path(env_p).expanduser())
    here = Path(__file__).resolve()
    for par in here.parents:
        cands.append(par / "RoboDojo" / "repos" / "RoboDojo" / "XPolicyLab" / "policy" / "TVWLA_Harness" / "wan_wam_runtime")
        cands.append(par / "policy" / "TVWLA_Harness" / "wan_wam_runtime")
        cands.append(par / "wan_wam_runtime")
    for root in cands:
        if (root / "src" / "world_action_model" / "models" / "giga_world_policy.py").is_file():
            return root.resolve()
    return None


def _ensure_wan_runtime_on_syspath(runtime_root: Path) -> None:
    src_str = str(runtime_root / "src")
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


class TVWLAWanWAMEngine:
    """Dual-mode (`wam_memory` / `wam_flash`) 5B Wan-DynamicMoT WAM engine with Tactile/CBF Best-of-K scoring."""

    def __init__(
        self,
        checkpoint_dir: Optional[str | Path],
        runtime_root: Optional[str | Path] = None,
        deploy_config: Optional[str | Path] = None,
        device: str = "cuda:0",
        base_seed: int = 42,
        policy_override: Optional[Any] = None,
        ik_override: Optional[Any] = None,
    ) -> None:
        rt_root = resolve_wan_wam_runtime_root(runtime_root)
        if rt_root is None:
            raise FileNotFoundError("Could not locate `wan_wam_runtime/` directory for TVWLAWanWAMEngine.")
        self.runtime_root = rt_root
        _ensure_wan_runtime_on_syspath(rt_root)

        from world_action_model.models.deploy_execution import (  # type: ignore[import-not-found]
            ActionExecution,
            chunk_distance,
            coherence_distance,
        )
        from world_action_model.models.robodojo_geometry import (  # type: ignore[import-not-found]
            eef20_to_native,
            state_to_eef20,
            transform,
        )
        from world_action_model.models.robodojo_ik import PolicyIK  # type: ignore[import-not-found]

        self._ActionExecution = ActionExecution
        self._chunk_distance = chunk_distance
        self._coherence_distance = coherence_distance
        self._eef20_to_native = eef20_to_native
        self._state_to_eef20 = state_to_eef20
        self._transform = transform

        self.base_seed = int(os.environ.get("GWP_POLICY_SEED") or base_seed)
        self.active_seed = self.base_seed
        self.rsi_branch_idx = 0
        self.checkpoint_dir = str(checkpoint_dir) if checkpoint_dir is not None else "mock_override"

        if policy_override is not None:
            self.policy = policy_override
        else:
            if checkpoint_dir is None:
                raise ValueError("checkpoint_dir is required unless policy_override is supplied.")
            ckpt_p = Path(checkpoint_dir).expanduser().resolve()
            if not (ckpt_p / "config.yaml").is_file():
                raise FileNotFoundError(f"5B Wan-WAM checkpoint config.yaml not found under {ckpt_p}")
            cfg_p = Path(deploy_config).expanduser().resolve() if deploy_config else (rt_root / "configs" / "robodojo_eval.yaml")
            from world_action_model.models.giga_world_policy import GigaWorldPolicy  # type: ignore[import-not-found]

            self.policy = GigaWorldPolicy(
                str(ckpt_p),
                device=device,
                deploy_config=str(cfg_p),
                seed=self.base_seed,
            )

        if ik_override is not None:
            self.ik = ik_override
        else:
            deploy_cfg = getattr(self.policy, "deploy_config", {}) or {}
            ik_cfg = dict((deploy_cfg.get("robodojo") or {}).get("policy_ik") or {})
            ik_cfg["enabled"] = True
            if not ik_cfg.get("urdf"):
                ik_cfg["urdf"] = str(rt_root / "configs" / "robots" / "x5" / "X5A.urdf")
            if not ik_cfg.get("collision_yml"):
                ik_cfg["collision_yml"] = str(rt_root / "configs" / "robots" / "x5" / "curobo.yml")
            self.ik = PolicyIK(ik_cfg)

        exec_cfg = getattr(self.policy, "execution_config", None) or {
            "max_executed_steps": 16,
            "sample_selection": {"mode": "coherence", "num_samples": 4, "seed_stride": 7919, "coherence_decay": 0.9},
            "contact_latch": {"enabled": True, "grip_horizon": 0.3, "params": {"gap": 0.025, "thin": 0.15, "thin_exit": 0.2}},
        }
        exec_horizon = int(getattr(self.policy, "execution_horizon", 32))
        binary_dims = tuple(getattr(getattr(self.policy, "codec", None), "binary_dims", ()) or ())
        self._exec_cfg = exec_cfg
        self._exec_horizon = exec_horizon
        self._binary_dims = binary_dims

        self.param_count: int = int(
            sum(p.numel() for p in self.policy.model.parameters())
            if hasattr(self.policy, "model") and hasattr(self.policy.model, "parameters")
            else 5_000_000_000
        )

        self.episode_id: int = 0
        self.control_step: int = 0
        self._last_recorded_step: int = -1
        self._latest_encoded: Optional[Dict[str, Any]] = None
        self._latest_joints: Dict[str, np.ndarray] = {"left": HOME_Q.copy(), "right": HOME_Q.copy()}
        self._buffer: Deque[np.ndarray] = deque()
        self._execution = self._ActionExecution(self._exec_cfg, self._exec_horizon, self._binary_dims)
        self.last_chunk_metrics: Dict[str, Any] = {}

        if policy_override is None:
            self._warm_up()
        self.reset()

    def _warm_up(self) -> None:
        from world_action_model.models.gwp_io import CAMERAS  # type: ignore[import-not-found]

        state = np.zeros(20, dtype=np.float32)
        state[[3, 7, 13, 17]] = 1.0
        self.policy.predict_chunk(
            {
                "images": {name: np.zeros((480, 640, 3), dtype=np.uint8) for name in CAMERAS},
                "state": state,
                "prompt": "warm up",
                "control_step": 0,
                "episode_id": "warm-up",
                "env_idx": 0,
            }
        )

    def reset(self) -> None:
        """Full per-episode isolation reset."""
        self.active_seed = self.base_seed
        self.rsi_branch_idx = 0
        self.policy.reset(seed=self.base_seed)
        if self.ik is not None:
            self.ik.reset()
        self.episode_id += 1
        self.control_step = 0
        self._last_recorded_step = -1
        self._latest_encoded = None
        self._latest_joints = {"left": HOME_Q.copy(), "right": HOME_Q.copy()}
        self._buffer.clear()
        self._execution = self._ActionExecution(self._exec_cfg, self._exec_horizon, self._binary_dims)
        self.last_chunk_metrics = {}

    def trigger_flash_recovery(self) -> int:
        """Switch to `wam_flash` RSI recovery branch: flush coherence lock-in & shift flow noise seed."""
        self.rsi_branch_idx += 1
        self.active_seed = self.base_seed + self.rsi_branch_idx * 31337
        self._buffer.clear()
        self._execution.previous_tail = None
        latch = getattr(self._execution, "latch", None)
        if latch is not None:
            for arm in getattr(latch, "arms", ()):
                if not getattr(arm, "latched", False):
                    arm.reset()
        return self.active_seed

    def resume_memory_mode(self) -> None:
        """Return to primary `wam_memory` coherence mode while keeping continuous HistoryWindow intact."""
        if self.rsi_branch_idx == 0:
            self.active_seed = self.base_seed

    @staticmethod
    def _to_pil_rgb(value: Any) -> Image.Image:
        if isinstance(value, Image.Image):
            return value.convert("RGB")
        arr = np.asarray(value)
        if arr.ndim != 3 or arr.shape[2] < 3 or 0 in arr.shape:
            raise ValueError("Expected HxWx3 decoded RGB image array")
        arr = arr[:, :, :3]
        if np.issubdtype(arr.dtype, np.floating):
            scale = 255.0 if float(np.nanmax(arr)) <= 1.5 else 1.0
            arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(np.ascontiguousarray(arr), mode="RGB")

    def _complete_state_for_eef20(self, raw_state: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        st = dict(raw_state)
        joints: Dict[str, np.ndarray] = {}
        for side in ("left", "right"):
            q = np.asarray(st.get(f"{side}_arm_joint_state", HOME_Q), dtype=np.float64).reshape(-1)[:6]
            if q.size < 6:
                q = np.pad(q, (0, 6 - q.size))
            joints[side] = q
            if f"{side}_ee_joint_state" not in st:
                st[f"{side}_ee_joint_state"] = np.array([1.0], dtype=np.float32)
            else:
                g = np.asarray(st[f"{side}_ee_joint_state"], dtype=np.float64).reshape(-1)
                st[f"{side}_ee_joint_state"] = np.array([float(np.clip(g[0] if g.size else 1.0, 0.0, 1.0))], dtype=np.float32)
            if st.get(f"{side}_ee_pose") is None:
                base_pose = self.ik.kinematics.fk(q)
                st[f"{side}_ee_pose"] = self._transform(base_pose[None], side, to_world=True)[0].astype(np.float64)
        return st, joints

    def cache_raw_obs(self, raw_obs: Dict[str, Any]) -> None:
        """Decode and stage the latest raw XPolicyLab observation (zero HistoryWindow mutation until step emits)."""
        vision = raw_obs.get("vision") if isinstance(raw_obs.get("vision"), dict) else {}
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        images: Dict[str, Image.Image] = {}
        for src_k, dst_k in (
            ("cam_head", "head_camera"),
            ("cam_left_wrist", "left_wrist_camera"),
            ("cam_right_wrist", "right_wrist_camera"),
        ):
            entry = vision.get(src_k)
            color = entry.get("color") if isinstance(entry, dict) else None
            images[dst_k] = self._to_pil_rgb(color if color is not None else blank)

        inst = raw_obs.get("instruction", raw_obs.get("task_instruction"))
        if isinstance(inst, (list, tuple)):
            inst = inst[0] if inst else None
        if isinstance(inst, np.ndarray):
            inst = inst.item() if inst.shape == () else (inst.reshape(-1)[0] if inst.size else None)
        if isinstance(inst, (bytes, np.bytes_)):
            inst = bytes(inst).decode("utf-8")
        prompt = str(inst).strip() if inst is not None else ""

        raw_state = raw_obs.get("state") if isinstance(raw_obs.get("state"), dict) else {}
        st_full, joints = self._complete_state_for_eef20(raw_state)
        self._latest_joints = joints
        self._latest_encoded = {
            "images": images,
            "state": self._state_to_eef20(st_full),
            "prompt": prompt or "follow the instruction",
        }

    def record_passive_step(self) -> None:
        """Record the staged observation into `HistoryWindow` when a non-WAM skill advances 1 sim step."""
        if self._latest_encoded is None or self._last_recorded_step == self.control_step:
            return
        obs_payload = dict(
            self._latest_encoded,
            env_idx=0,
            control_step=self.control_step,
            episode_id=self.episode_id,
        )
        self.policy._prepare(obs_payload, "action")
        self._buffer.clear()
        self._execution.previous_tail = None
        self._last_recorded_step = self.control_step
        self.control_step += 1

    def _score_candidate_chunks(
        self,
        chunks: Sequence[np.ndarray],
        slip_probs: Tuple[float, float],
        holding_flags: Tuple[bool, bool],
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Combine WAM coherence/medoid score with Cross-Arm EEF Collision & Mini-TWM Slip-Drop penalties."""
        arrs = [np.asarray(c, dtype=np.float32) for c in chunks]
        if len(arrs) == 1:
            return arrs[0], {"selected_idx": 0, "num_candidates": 1, "cbf_penalties": [0.0], "twm_penalties": [0.0]}

        tail = self._execution.previous_tail
        sel_cfg = self._execution.selection
        if sel_cfg is not None and sel_cfg["mode"] == "coherence" and tail is not None and len(tail) >= 4:
            base_scores = [float(self._coherence_distance(c, tail, sel_cfg["coherence_decay"])) for c in arrs]
        else:
            n = len(arrs)
            base_scores = [
                sum(0.0 if i == j else float(self._chunk_distance(arrs[i], arrs[j])) for j in range(n))
                for i in range(n)
            ]

        cbf_penalties: List[float] = []
        twm_penalties: List[float] = []
        total_scores: List[float] = []
        probe_idxs = (0, 4, 8, 12)

        for idx, c in enumerate(arrs):
            cbf_pen = 0.0
            twm_pen = 0.0
            for ti in probe_idxs:
                if ti >= len(c):
                    continue
                nat = self._eef20_to_native(c[ti])
                p_l = nat["left_ee_pose"][:3]
                p_r = nat["right_ee_pose"][:3]
                dist_lr = float(np.linalg.norm(p_l - p_r))
                # Penalize dangerous dual-EE crash (< 38 mm) or deep table penetration (z < 0.725 m)
                if dist_lr < 0.038:
                    cbf_pen += (0.038 - dist_lr) * 25.0
                if float(p_l[2]) < 0.725:
                    cbf_pen += (0.725 - float(p_l[2])) * 20.0
                if float(p_r[2]) < 0.725:
                    cbf_pen += (0.725 - float(p_r[2])) * 20.0

                # Mini-TWM slip guard: ONLY during active lateral mid-air transport (> 4.5 cm travel & > 5.5 cm above table)
                # with high slip risk (> 0.65), penalize sudden accidental jaw pop — never blocking stationary placement releases!
                p_l0 = self._eef20_to_native(c[0])["left_ee_pose"][:3]
                p_r0 = self._eef20_to_native(c[0])["right_ee_pose"][:3]
                if (
                    holding_flags[0]
                    and slip_probs[0] > 0.65
                    and float(p_l[2]) > TABLE_Z + 0.055
                    and float(np.linalg.norm(p_l[:2] - p_l0[:2])) > 0.045
                    and float(c[ti, 9]) > 0.92
                ):
                    twm_pen += 0.35 * float(slip_probs[0])
                if (
                    holding_flags[1]
                    and slip_probs[1] > 0.65
                    and float(p_r[2]) > TABLE_Z + 0.055
                    and float(np.linalg.norm(p_r[:2] - p_r0[:2])) > 0.045
                    and float(c[ti, 19]) > 0.92
                ):
                    twm_pen += 0.35 * float(slip_probs[1])

            cbf_penalties.append(round(cbf_pen, 4))
            twm_penalties.append(round(twm_pen, 4))
            total_scores.append(base_scores[idx] + cbf_pen + twm_pen)

        best_idx = int(np.argmin(total_scores))
        info = {
            "selected_idx": best_idx,
            "num_candidates": len(arrs),
            "active_seed": self.active_seed,
            "rsi_branch_idx": self.rsi_branch_idx,
            "cbf_penalties": cbf_penalties,
            "twm_penalties": twm_penalties,
        }
        return arrs[best_idx], info

    def step_action(
        self,
        slip_probs: Tuple[float, float] = (0.0, 0.0),
        ppo_grip_deltas: Tuple[float, float] = (0.0, 0.0),
    ) -> Dict[str, np.ndarray]:
        """Advance 1 native 25 Hz control step: HistoryWindow -> Best-of-K Flow -> ContactLatch -> PolicyIK."""
        if self._latest_encoded is None:
            raise RuntimeError("cache_raw_obs() must be called before step_action()")

        obs_payload = dict(
            self._latest_encoded,
            env_idx=0,
            control_step=self.control_step,
            episode_id=self.episode_id,
        )
        _, frames, state_norm, prompt = self.policy._prepare(obs_payload, "action")
        self._last_recorded_step = self.control_step

        latch = getattr(self._execution, "latch", None)
        holding_flags = (
            bool(latch.arms[0].latched) if latch is not None else False,
            bool(latch.arms[1].latched) if latch is not None else False,
        )

        if not self._buffer:
            seeds = self._execution.sample_seeds(self.active_seed)
            if hasattr(self.policy, "_generate_multi"):
                chunks = self.policy._generate_multi(frames, state_norm, prompt, seeds)
            else:
                chunks = [self.policy._generate(frames, state_norm, prompt, seed=s)["actions"] for s in seeds]
            chosen_chunk, c_info = self._score_candidate_chunks(chunks, slip_probs=slip_probs, holding_flags=holding_flags)
            self.last_chunk_metrics = c_info
            self._buffer.extend(self._execution.prepare(chosen_chunk))

        raw_act = self._execution.emit(self._buffer.popleft())
        remaining = len(self._buffer)
        latched_act = self._execution.latch_action(raw_act, self._latest_encoded["state"], remaining)

        # Residual PPO slip reinforcement ONLY when ContactLatch confirms active object grasp & Mini-TWM flags slip risk
        if latch is not None:
            for arm_i, g_dim in ((0, 9), (1, 19)):
                if latch.arms[arm_i].latched and slip_probs[arm_i] > 0.45 and ppo_grip_deltas[arm_i] < 0.0:
                    latched_act[g_dim] = float(np.clip(latched_act[g_dim] + ppo_grip_deltas[arm_i], 0.0, 1.0))

        self.control_step += 1
        native = self._eef20_to_native(latched_act)
        joint_dict = self.ik.convert(0, [native], self._latest_joints)[0]
        return {
            "left_arm_joint_state": np.asarray(joint_dict["left_arm_joint_state"], dtype=np.float32).reshape(6),
            "left_ee_joint_state": np.asarray(joint_dict["left_ee_joint_state"], dtype=np.float32).reshape(1),
            "right_arm_joint_state": np.asarray(joint_dict["right_arm_joint_state"], dtype=np.float32).reshape(6),
            "right_ee_joint_state": np.asarray(joint_dict["right_ee_joint_state"], dtype=np.float32).reshape(1),
        }

    def latch_stats(self) -> Dict[str, Any]:
        latch = getattr(self._execution, "latch", None)
        return dict(latch.stats) if latch is not None else {}
