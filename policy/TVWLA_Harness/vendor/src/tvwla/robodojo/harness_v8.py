"""TVWLA-Harness v8.0 — Compliant `Agent + WAM` Dual-Loop Architecture for RoboDojo-Agent.

Combines all five core TVWLA pillars with a unified multi-task Causal World-Action Model
(`TVWLACausalWAM`) and Section 2 test-time official demonstration grounding:
  1. Slow-Loop Multimodal Inner Agent (`qwen3.8-max-0902`):
     - Persistent episode-local `EpisodeMemory` (`memory_notes`, `tracked_objects`, `failed_attempts`,
       `turn_history`, causal visual-kinematic memory ring buffer).
     - Section 2 Test-Time Official Demo Grounding: computed ONLY after an evaluation episode starts
       (`update_obs` / `get_action`), matching live natural-language `obs["instruction"]` against
       official `data/RoboDojo_lerobot_v21_video/meta/tasks.jsonl` (zero `task_name` routing, zero
       pre-testing cache, zero trajectory replay, wiped completely on `reset()`).
     - Orchestrates checkpoint-backed WAM Skills (`wam_memory`, `wam_flash`) alongside fast multi-view
       stereo-triangulated geometric & active-perception skills (`observe_wait`, `inspect_point`,
       `pick`, `place`, `insert`, `push_slide`, `press_point`, `rotate_wrist`, `tilt_pour`,
       `return_home`, `finish`). Each chunk returns control to the Inner Agent for `VerifyEffect` & RSI.
  2. Mid-Loop Unified Multi-Task Causal World-Action Model (`TVWLACausalWAM`):
     - Single frozen checkpoint trained solely on official `data/RoboDojo_lerobot_v21_video` across
       all 35 ARX X5A tasks (`wam_memory` uses causal episodic visual-state memory tokens;
       `wam_flash` masks episodic memory for stateless reactive control).
     - Re-queried closed-loop every `wam_replan_steps = 12` steps with temporal overlap blending.
  3. Fast-Loop 25 Hz Zero-Pixel Tactile & Geometric Safety Kernel:
     - Exact ARX X5A dual-arm kinematics + cross-arm CBF safety guard + canonical 16D `ContactObserver`
     - Frozen 463,634-parameter `Mini-TWM + Residual PPO` tactile slip-tightening & `GateMode.ABORT`
       preemption active across BOTH WAM chunks and geometric precision skills.
"""

from __future__ import annotations

from collections import deque
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from tvwla.config import TVWLAConfig, load_config
from tvwla.embodiment.bimanual_harness import BimanualHarness
from tvwla.fast_loop.reflex import TactileReflexEngine
from tvwla.llm.protocol import VLMClientProtocol
from tvwla.llm.qwen_client import QwenMultimodalClient
from tvwla.math_utils.lie import log_so3, slerp_so3
from tvwla.robodojo.causal_wam import (
    ARM_INDICES,
    GRIP_INDICES,
    FrozenLanguageEncoder,
    TVWLACausalWAM,
    WAMConfig,
    compute_3d_fk_features_single,
    preprocess_rgb_tensor,
)
from tvwla.robodojo.wan_wam_engine import TVWLAWanWAMEngine, resolve_wan_wam_runtime_root
from tvwla.robodojo.contact_observer import ContactObserver
from tvwla.robodojo.harness_v7 import (
    MotionSegment,
    SkillExecutionState,
    _ArmStateV7,
    _clamp_workspace,
    _min_jerk,
    _V7Obs,
)
from tvwla.robodojo.kinematics_and_cameras import (
    ARM_BASES,
    CameraModel,
    HOME_Q,
    JOINT_LIMITS_HIGH,
    JOINT_LIMITS_LOW,
    RoboDojoCameraRig,
    TABLE_Z,
    annotate_camera_for_vlm,
    fk_x5a_world,
    grasp_tcp_rotation,
    gripper_holding_object,
    triangulate_rays,
)
from tvwla.schemas.ipc import SkillCommand
from tvwla.schemas.robot import RobotFeedback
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

_FALLBACK_V8_PROMPT = (
    "You are the frozen slow-loop Inner Agent of TVWLA-Harness v8.0 (Agent + Causal WAM + 463k Tactile Reflex). "
    "Return ONLY strict compact JSON with observation_summary, memory_notes, rsi_reflection, record_objects, skill, and params."
)

_STOPWORDS = {
    "the", "a", "an", "to", "into", "onto", "on", "in", "of", "and", "then", "with", "from",
    "all", "by", "for", "it", "them", "their", "is", "are", "be", "as", "at", "up", "down",
}


def _tokenize_words(text: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
    return {w for w in words if len(w) > 1 and w not in _STOPWORDS}


class TestTimeOfficialDemoGrounder:
    """Section 2 compliant test-time official demonstration analyzer.

    - Stores ZERO precomputed task summaries or plans before episode start.
    - Only after an episode starts (`analyze_for_live_episode`), matches the live natural-language
      `instruction` / `detailed_instruction` against raw `meta/tasks.jsonl` (never uses `task_name`!),
      opens 1 official demonstration episode, and extracts a high-level stage/regime summary + 3
      visual reference frames (start / mid / goal) for the current episode ONLY.
    - NEVER copies or replays demonstration joint/EEF trajectories.
    """

    def __init__(self, official_data_dir: Optional[Path] = None) -> None:
        self.data_dir = self._discover_data_dir(official_data_dir)
        self._tasks_raw: Optional[List[Tuple[int, str, set[str]]]] = None

    @staticmethod
    def _discover_data_dir(explicit: Optional[Path]) -> Optional[Path]:
        cands: List[Path] = []
        if explicit is not None:
            cands.append(Path(explicit))
        env_p = os.environ.get("ROBODOJO_OFFICIAL_DATA_DIR")
        if env_p:
            cands.append(Path(env_p))
        here = Path(__file__).resolve()
        for par in here.parents:
            cands.append(par / "RoboDojo" / "data" / "RoboDojo_lerobot_v21_video")
            cands.append(par / "data" / "RoboDojo_lerobot_v21_video")
        for c in cands:
            if (c / "meta" / "tasks.jsonl").is_file():
                return c
        return None

    def _load_task_index_table(self) -> List[Tuple[int, str, set[str]]]:
        if self._tasks_raw is not None:
            return self._tasks_raw
        out: List[Tuple[int, str, set[str]]] = []
        if self.data_dir is None:
            self._tasks_raw = out
            return out
        p = self.data_dir / "meta" / "tasks.jsonl"
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    t_str = str(obj["task"])
                    out.append((int(obj["task_index"]), t_str, _tokenize_words(t_str)))
        self._tasks_raw = out
        return out

    def analyze_for_live_episode(
        self,
        instruction: str,
        detailed_instruction: str,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[np.ndarray]]:
        """Compute episode-local high-level stage brief + `[START | MID | GOAL]` RGB strip after episode start."""
        if self.data_dir is None:
            return None, None
        tasks_tbl = self._load_task_index_table()
        if not tasks_tbl:
            return None, None

        q_short = _tokenize_words(instruction)
        q_full = _tokenize_words(f"{instruction} {detailed_instruction[:400]}")
        best_score = 0.0
        best_t_idx = -1
        best_t_text = ""
        for t_idx, t_str, t_words in tasks_tbl:
            if not t_words:
                continue
            inter_s = len(q_short & t_words)
            union_s = max(len(q_short | t_words), 1)
            jaccard_s = inter_s / union_s
            recall_f = len(q_full & t_words) / len(t_words)
            score = 0.70 * jaccard_s + 0.30 * recall_f
            if score > best_score:
                best_score = score
                best_t_idx = t_idx
                best_t_text = t_str

        if best_t_idx < 0 or best_score < 0.18:
            return None, None

        # Read 1 official demonstration parquet + 3 keyframe thumbnails from cam_high MP4
        ep_idx = best_t_idx * 100
        chunk = ep_idx // 1000
        pq_path = self.data_dir / f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet"
        if not pq_path.is_file():
            return None, None

        try:
            import pyarrow.parquet as pq

            tbl = pq.read_table(pq_path)
            st = np.stack(tbl["observation.state"].to_pylist()).astype(np.float32)
            T = int(st.shape[0])
            if T < 5:
                return None, None

            # 1. Detect initial passive observation window (e.g. watching demonstrator / conveyor / opponent)
            arm_disp = np.max(np.abs(st[:, ARM_INDICES] - st[0:1, ARM_INDICES]), axis=1)
            moving_idxs = np.where(arm_disp > 0.035)[0]
            initial_wait_steps = int(moving_idxs[0]) if len(moving_idxs) > 0 else T

            # 2. Detect active arm regime & high-level grasp/release count + operating Z band (zero XY coordinates!)
            left_move = float(np.max(np.abs(st[:, :6] - st[0:1, :6]))) > 0.08
            right_move = float(np.max(np.abs(st[:, 7:13] - st[0:1, 7:13]))) > 0.08
            active_arms = "both" if (left_move and right_move) else ("left" if left_move else ("right" if right_move else "none"))

            stages: List[str] = []
            z_samples: List[float] = []
            prev_gl, prev_gr = float(st[0, 6]), float(st[0, 13])
            for ti in range(1, T, 4):
                gl, gr = float(st[ti, 6]), float(st[ti, 13])
                pct = int(round(100.0 * ti / max(T - 1, 1)))
                if prev_gl >= 0.55 and gl < 0.45:
                    z_l = float(fk_x5a_world("left", st[ti, :6])["tcp"][2, 3])
                    z_samples.append(z_l)
                    stages.append(f"~{pct}%:left_close(z≈{z_l:.2f}m)")
                elif prev_gl < 0.45 and gl >= 0.65:
                    z_l = float(fk_x5a_world("left", st[ti, :6])["tcp"][2, 3])
                    stages.append(f"~{pct}%:left_open(z≈{z_l:.2f}m)")
                if prev_gr >= 0.55 and gr < 0.45:
                    z_r = float(fk_x5a_world("right", st[ti, 7:13])["tcp"][2, 3])
                    z_samples.append(z_r)
                    stages.append(f"~{pct}%:right_close(z≈{z_r:.2f}m)")
                elif prev_gr < 0.45 and gr >= 0.65:
                    z_r = float(fk_x5a_world("right", st[ti, 7:13])["tcp"][2, 3])
                    stages.append(f"~{pct}%:right_open(z≈{z_r:.2f}m)")
                prev_gl, prev_gr = gl, gr

            ends_home = bool(
                float(np.max(np.abs(st[-1, :6] - HOME_Q))) < 0.20
                and float(np.max(np.abs(st[-1, 7:13] - HOME_Q))) < 0.20
            )
            brief = {
                "matched_demo_task": best_t_text,
                "demo_steps_25hz": T,
                "initial_static_wait_steps": initial_wait_steps,
                "observation_first_task": bool(initial_wait_steps >= 45),
                "active_arms": active_arms,
                "grasp_height_band_m": (
                    [round(min(z_samples), 3), round(max(z_samples), 3)] if z_samples else [0.785, 0.820]
                ),
                "stage_transitions": stages[:16],
                "demo_ends_at_home": ends_home,
            }
        except Exception as exc:
            logger.debug("Demo parquet summary skipped: %s", exc)
            return None, None

        # Optional 3-panel visual thumbnail strip `[START | MID | GOAL]` from cam_high MP4
        strip_rgb: Optional[np.ndarray] = None
        mp4_p = self.data_dir / f"videos/chunk-{chunk:03d}/observation.images.cam_high/episode_{ep_idx:06d}.mp4"
        if mp4_p.is_file() and mp4_p.stat().st_size > 1024:
            try:
                import av

                c = av.open(str(mp4_p))
                want = {0, T // 2, max(0, T - 2)}
                picked: Dict[int, np.ndarray] = {}
                for fi, frame in enumerate(c.decode(video=0)):
                    if fi in want:
                        rf = frame.reformat(width=212, height=160, format="rgb24")
                        picked[fi] = rf.to_ndarray()
                    if len(picked) == len(want):
                        break
                c.close()
                ordered = [picked[k] for k in sorted(picked.keys())]
                if len(ordered) >= 2:
                    strip_rgb = np.concatenate(ordered, axis=1)
            except Exception as exc:
                logger.debug("Demo MP4 thumbnail skipped: %s", exc)

        return brief, strip_rgb


@dataclass
class WAMExecutionState:
    """Closed-loop WAM Skill execution state (`wam_memory` or `wam_flash`), returning control to Agent after budget."""

    mode: str  # "wam_memory" | "wam_flash"
    use_memory: bool
    horizon_budget: int
    focus_hint: str = ""
    replan_interval: int = 12
    steps_done: int = 0
    current_chunk: Optional[np.ndarray] = None  # (H, 14)
    chunk_cursor: int = 0
    prev_tail: Optional[np.ndarray] = None  # remaining steps from previous chunk for smooth temporal blending
    aborted: bool = False
    abort_reason: str = ""
    early_settled: bool = False
    early_stalled: bool = False
    still_counter: int = 0
    min_cross_arm_mm: float = 999.0
    peak_surprise: float = 0.0
    max_slip_prob: float = 0.0
    max_force_n: float = 0.0
    gate_modes: Dict[str, int] = field(default_factory=dict)
    last_wm_grip_prob: List[float] = field(default_factory=lambda: [0.0, 0.0])
    ensemble_chunks: List[Tuple[int, np.ndarray]] = field(default_factory=list)
    start_tcp_left: Optional[np.ndarray] = None
    start_tcp_right: Optional[np.ndarray] = None
    max_tcp_disp_m: float = 0.0
    start_latch_total: int = 0
    win_tcp_l: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=150))
    win_tcp_r: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=150))
    win_q_lr: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=150))
    win_latch: Deque[int] = field(default_factory=lambda: deque(maxlen=150))


@dataclass
class EpisodeSessionV8:
    """Strictly isolated per-episode state (100% wiped on every reset())."""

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
    active_wam: Optional[WAMExecutionState] = None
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
    last_dp_res: Dict[str, np.ndarray] = field(
        default_factory=lambda: {"left": np.zeros(3, dtype=np.float64), "right": np.zeros(3, dtype=np.float64)}
    )
    last_dg_res: Dict[str, float] = field(default_factory=lambda: {"left": 0.0, "right": 0.0})
    last_force_n: Dict[str, float] = field(default_factory=lambda: {"left": 0.0, "right": 0.0})
    contact_observers: Dict[str, ContactObserver] = field(default_factory=dict)

    # v8.0 Causal Episodic Memory Buffers & Test-Time Demo Brief (strictly episode-local!)
    prop_ring: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=96))
    mem_kin_history: List[Tuple[int, np.ndarray]] = field(default_factory=list)
    mem_vis_history: List[Tuple[int, np.ndarray]] = field(default_factory=list)
    mem_vis_early_rgb: Optional[Tuple[int, np.ndarray]] = None
    mem_vis_recent_rgb: Optional[Tuple[int, np.ndarray]] = None
    last_mem_record_step: int = -999
    episode_demo_brief: Optional[Dict[str, Any]] = None
    episode_demo_strip: Optional[np.ndarray] = None
    demo_analyzed: bool = False
    cached_lang_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    last_compiled_skill: str = ""


class TVWLAHarnessV8Agent:
    """Competition-Compliant TVWLA-Harness v8.0 (`Agent + Causal WAM + 463k Tactile Reflex`) for RoboDojo."""

    WAIT_SENTINEL = [{"tvwla_wait": True}]
    FINISH_SENTINEL = [{"tvwla_finish": True}]

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        checkpoint_path: Optional[str | Path] = None,
        wam_checkpoint_path: Optional[str | Path] = None,
        wan_wam_dir: Optional[str | Path] = None,
        wan_wam_runtime_root: Optional[str | Path] = None,
        wan_wam_engine: Optional[TVWLAWanWAMEngine] = None,
        wan_base_seed: int = 42,
        system_prompt_path: Optional[str | Path] = None,
        official_data_dir: Optional[str | Path] = None,
        vlm_client: Optional[VLMClientProtocol] = None,
        use_vlm: bool = True,
        non_blocking_wait: bool = True,
        micro_chunk_steps: int = 4,
        wam_micro_chunk_steps: int = 8,
        wam_replan_steps: int = 8,
        max_vlm_turns: int = 24,
        enable_ppo_residual: bool = True,
        residual_pos_scale_m: float = 0.005,
        pretrained_wam_backbones: bool = True,
        device: Optional[str] = None,
        save_debug_dir: Optional[str | Path] = None,
    ) -> None:
        cfg_file = Path(config_path) if config_path else (Path(__file__).resolve().parents[3] / "configs" / "robodojo_arx_x5.yaml")
        self.cfg: TVWLAConfig = load_config(cfg_file)
        self.cfg.run_mode = "competition"
        self.use_vlm = bool(use_vlm)
        self.non_blocking_wait = bool(non_blocking_wait)
        self.micro_chunk_steps = max(1, int(micro_chunk_steps))
        self.wam_micro_chunk_steps = max(1, int(wam_micro_chunk_steps))
        self.wam_replan_steps = max(4, int(wam_replan_steps))
        self.max_vlm_turns = int(max_vlm_turns)
        self.enable_ppo_residual = bool(enable_ppo_residual)
        self.residual_pos_scale_m = float(residual_pos_scale_m)
        self.save_debug_dir = Path(save_debug_dir) if save_debug_dir else None
        self.device = torch.device(device if device else ("cuda:0" if torch.cuda.is_available() else "cpu"))

        # 1. Frozen task-agnostic system prompt
        p_path = Path(system_prompt_path) if system_prompt_path else _DEFAULT_PROMPT_PATH
        if p_path.exists():
            self.system_prompt = p_path.read_text(encoding="utf-8").strip()
            self.system_prompt_path = str(p_path)
        else:
            self.system_prompt = _FALLBACK_V8_PROMPT
            self.system_prompt_path = "fallback_inline"
        self.system_prompt_sha256 = hashlib.sha256(self.system_prompt.encode("utf-8")).hexdigest()

        # 2. Exact ARX X5A dual-arm kinematics + cross-arm CBF Diff-IK + calibrated 3-camera rig
        self.bimanual = BimanualHarness.from_dual_arm_config(self.cfg)
        self.camera_rig = RoboDojoCameraRig()

        # 3. Frozen 463,634-parameter Mini-TWM + Residual PPO fast tactile reflex kernel
        self.weight_lock = threading.Lock()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.twm = MiniTWM(self.cfg.tactile_world_model)
            self.ppo = ResidualPPOPolicy(self.cfg.residual_ppo)

        self.checkpoint_path: Optional[str] = None
        if checkpoint_path is not None:
            cp = Path(checkpoint_path)
            if not cp.exists():
                raise FileNotFoundError(f"TVWLA tactile frozen checkpoint not found: {cp}")
            blob = torch.load(cp, map_location="cpu", weights_only=False)
            self.twm.load_state_dict(blob["twm"])
            self.ppo.load_state_dict(blob["ppo"])
            self.checkpoint_path = str(cp)

        self.twm.eval()
        self.ppo.eval()
        for p in self.twm.parameters():
            p.requires_grad_(False)
        for p in self.ppo.parameters():
            p.requires_grad_(False)

        self.tactile_param_count = sum(p.numel() for p in self.twm.parameters()) + sum(
            p.numel() for p in self.ppo.parameters()
        )
        self.reflex_left = TactileReflexEngine(self.cfg, self.twm, self.ppo, self.weight_lock)
        self.reflex_right = TactileReflexEngine(self.cfg, self.twm, self.ppo, self.weight_lock)

        # 4. World-Action Model Engine:
        #    Primary: Pretrained 5B Wan-DynamicMoT WAM (`TVWLAWanWAMEngine`, Apache-2.0) when `wan_wam_dir` / `wan_wam_engine` provided.
        #    Fallback / lightweight CI: `TVWLACausalWAM` when `wam_checkpoint_path` provided.
        self.wan_wam: Optional[TVWLAWanWAMEngine] = None
        self.wam: Optional[TVWLACausalWAM] = None
        self.lang_encoder: Optional[FrozenLanguageEncoder] = None
        self.wam_checkpoint_path: Optional[str] = None
        self.wam_param_count: int = 0
        if wan_wam_engine is not None:
            self.wan_wam = wan_wam_engine
            self.wam_checkpoint_path = self.wan_wam.checkpoint_dir
            self.wam_param_count = self.wan_wam.param_count
        elif wan_wam_dir is not None and (Path(wan_wam_dir) / "config.yaml").is_file():
            self.wan_wam = TVWLAWanWAMEngine(
                checkpoint_dir=wan_wam_dir,
                runtime_root=wan_wam_runtime_root,
                device=str(self.device),
                base_seed=int(wan_base_seed),
            )
            self.wam_checkpoint_path = self.wan_wam.checkpoint_dir
            self.wam_param_count = self.wan_wam.param_count
        elif wam_checkpoint_path is not None and Path(wam_checkpoint_path).is_file():
            wcp = Path(wam_checkpoint_path)
            wblob = torch.load(wcp, map_location="cpu", weights_only=False)
            wcfg_dict = wblob.get("wam_config", {})
            wcfg = WAMConfig(**{k: v for k, v in wcfg_dict.items() if k in WAMConfig.__dataclass_fields__})
            # Auto-detect ConvNeXt-Tiny vs unit-test CNN from checkpoint keys; never download ImageNet weights at load time!
            has_convnext = "vision.backbone.stem_0.weight" in wblob["model_state_dict"]
            self.wam = TVWLACausalWAM(
                wcfg,
                pretrained_backbones=has_convnext,
                download_backbone_weights=False,
            )
            self.wam.load_state_dict(wblob["model_state_dict"], strict=True)
            self.wam.to(self.device)
            self.wam.eval()
            for p in self.wam.parameters():
                p.requires_grad_(False)
            self.lang_encoder = FrozenLanguageEncoder(use_pretrained=pretrained_wam_backbones)
            self.wam_checkpoint_path = str(wcp)
            self.wam_param_count = sum(p.numel() for p in self.wam.parameters())

        self.trainable_param_count = self.tactile_param_count

        # 5. Section 2 Test-Time Official Demo Grounder (zero pre-testing summaries cached!)
        self.demo_grounder = TestTimeOfficialDemoGrounder(
            Path(official_data_dir) if official_data_dir else None
        )

        # 6. Frozen Qwen3.8-Max multimodal Inner Agent client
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

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tvwla_v8_vlm")
        self.session: EpisodeSessionV8 = self._new_session()
        self.last_diagnostics: Dict[str, Any] = {}

    def _new_session(self) -> EpisodeSessionV8:
        sess = EpisodeSessionV8()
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

    @property
    def has_any_wam(self) -> bool:
        return bool(self.wan_wam is not None or self.wam is not None)

    def reset(self) -> None:
        """Official XPolicyLab zero-arg reset: guarantees 100% episode isolation (wipes all memory & demo briefs)."""
        if self.session.pending_future is not None and not self.session.pending_future.done():
            self.session.pending_future.cancel()
        if self.wan_wam is not None:
            self.wan_wam.reset()
        self.session = self._new_session()
        self.last_diagnostics = {"reset": True}

    def on_trial_end(self, result: Optional[Dict[str, Any]] = None) -> None:
        if self.save_debug_dir is not None and self.session.trace_log:
            self.save_debug_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.save_debug_dir / f"episode_trace_v8_{int(time.time())}.json"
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
    def _obs_to_state14(obs: _V7Obs) -> np.ndarray:
        return np.concatenate(
            [
                obs.left.q.astype(np.float32),
                np.array([float(obs.left.grip_pos)], dtype=np.float32),
                obs.right.q.astype(np.float32),
                np.array([float(obs.right.grip_pos)], dtype=np.float32),
            ]
        )

    @staticmethod
    def _decode_raw_obs(raw_obs: Dict[str, Any]) -> _V7Obs:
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
        """Update episode-local state & causal memory buffer from public RGB + proprioceptive observation."""
        if self.wan_wam is not None:
            self.wan_wam.cache_raw_obs(raw_obs)
        norm = self._decode_raw_obs(raw_obs)
        sess = self.session
        sess.last_obs = norm
        if norm.instruction and not sess.instruction:
            sess.instruction = norm.instruction
        if norm.detailed_instruction and not sess.detailed_instruction:
            sess.detailed_instruction = norm.detailed_instruction

        s14 = self._obs_to_state14(norm)
        sess.prop_ring.append(s14)

        if len(sess.prop_ring) == 1:
            sess.last_cmd_q["left"] = norm.left.q.copy()
            sess.last_cmd_q["right"] = norm.right.q.copy()
            sess.last_cmd_grip["left"] = float(np.clip(norm.left.grip_pos, 0.0, 1.0))
            sess.last_cmd_grip["right"] = float(np.clip(norm.right.grip_pos, 0.0, 1.0))

        # Record causal episodic memory keyframes every 16 steps (even during `observe_wait`!)
        if sess.step_count - sess.last_mem_record_step >= 16:
            sess.last_mem_record_step = sess.step_count
            sess.mem_kin_history.append((sess.step_count, s14.copy()))
            if len(sess.mem_kin_history) > 64:
                # Subsample evenly to preserve full-episode causal history
                idxs = np.linspace(0, len(sess.mem_kin_history) - 1, 48, dtype=int)
                sess.mem_kin_history = [sess.mem_kin_history[int(i)] for i in idxs]
            if norm.head_rgb is not None:
                if sess.mem_vis_early_rgb is None:
                    sess.mem_vis_early_rgb = (sess.step_count, norm.head_rgb.copy())
                sess.mem_vis_recent_rgb = (sess.step_count, norm.head_rgb.copy())
                sess.mem_vis_history.append((sess.step_count, norm.head_rgb.copy()))
                if len(sess.mem_vis_history) > 24:
                    v_idxs = np.linspace(0, len(sess.mem_vis_history) - 1, 16, dtype=int)
                    sess.mem_vis_history = [sess.mem_vis_history[int(i)] for i in v_idxs]

    def update_obs_batch(self, obs_list: Sequence[Dict[str, Any]]) -> None:
        if len(obs_list) != 1:
            raise ValueError("TVWLA_Harness runs with eval_batch=false (1 environment per server).")
        self.update_obs(obs_list[0])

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

    # ------------------------------------------------------------------
    # Mid-Loop Causal WAM Closed-Loop Chunk Executor + 25 Hz Tactile Gate
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _query_causal_wam(self, obs: _V7Obs, wam_state: WAMExecutionState) -> np.ndarray:
        """Run one forward pass of `TVWLACausalWAM` on live 3-view RGB + proprioception + causal memory."""
        assert self.wam is not None and self.lang_encoder is not None
        sess = self.session
        cfg = self.wam.cfg
        dev = self.device

        # 1. Prepare 3 camera views `(1, 3, 3, 224, 224)`
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        v_list = [
            obs.head_rgb if obs.head_rgb is not None else blank,
            obs.left_wrist_rgb if obs.left_wrist_rgb is not None else blank,
            obs.right_wrist_rgb if obs.right_wrist_rgb is not None else blank,
        ]
        v_t = torch.stack([torch.from_numpy(np.ascontiguousarray(v)) for v in v_list], dim=0).unsqueeze(0).to(dev)
        views_norm = preprocess_rgb_tensor(v_t, cfg.image_size)

        # 2. Single-step current proprioception + analytical 30D 3D FK (zero clock leakage)
        cur_s14 = self._obs_to_state14(obs)
        fk_3d = compute_3d_fk_features_single(cur_s14, 0.0)

        # 3. Causal episodic memory tensors (early, mid, recent spatial visual keyframes + ordinal kinematic slots)
        km = cfg.max_mem_keyframes
        mem_kin_s = np.zeros((km, 14), dtype=np.float32)
        mem_kin_m = np.zeros((km, 2), dtype=np.float32)
        if sess.mem_kin_history:
            n_h = len(sess.mem_kin_history)
            sel = np.linspace(0, n_h - 1, num=min(km, n_h), dtype=int)
            for ki, idx_h in enumerate(sel):
                _, st_vec = sess.mem_kin_history[int(idx_h)]
                mem_kin_s[ki] = st_vec
                mem_kin_m[ki, 0] = float(ki) / float(max(km - 1, 1))
                mem_kin_m[ki, 1] = 1.0

        mem_kin_t = torch.cat(
            [
                self.wam.normalize_state(torch.from_numpy(mem_kin_s).to(dev)),
                torch.from_numpy(mem_kin_m).to(dev),
            ],
            dim=-1,
        ).unsqueeze(0)

        kv = cfg.max_vis_mem_frames
        mem_v_imgs = torch.zeros((1, kv, 3, cfg.image_size, cfg.image_size), dtype=torch.float32, device=dev)
        mem_v_valid = torch.zeros((1, kv), dtype=torch.bool, device=dev)
        vh = sess.mem_vis_history
        if len(vh) >= 1:
            chosen_v = [vh[0], vh[len(vh) // 2], vh[-1]][:kv]
            for mi, (_, rgb_arr) in enumerate(chosen_v):
                mem_v_imgs[0, mi] = preprocess_rgb_tensor(
                    torch.from_numpy(np.ascontiguousarray(rgb_arr)).to(dev), cfg.image_size
                )
                mem_v_valid[0, mi] = True

        # 4. Pure official short `obs["instruction"]` language tokens (100% zero train-test text distribution shift!)
        base_text = sess.instruction or (sess.detailed_instruction.splitlines()[0] if sess.detailed_instruction else "complete the manipulation task")
        if sess.cached_lang_emb is None:
            sess.cached_lang_emb = self.lang_encoder.encode([base_text], device=dev)
        lang_emb, lang_pad = sess.cached_lang_emb

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            pred_act, wm_info = self.wam.predict_action_chunk(
                views_norm=views_norm,
                prop_hist_raw=None,
                fk_3d_feat=torch.from_numpy(fk_3d).unsqueeze(0).to(dev),
                cur_state_raw=torch.from_numpy(cur_s14).unsqueeze(0).to(dev),
                lang_embeds=lang_emb,
                lang_pad_mask=lang_pad,
                mem_kin_in=mem_kin_t,
                use_memory=wam_state.use_memory,
                ode_steps=6,
                noise_scale=0.0,
                mem_head_norm=mem_v_imgs,
                mem_head_valid=mem_v_valid,
            )

        chunk_np = pred_act[0].float().cpu().numpy()  # (H, 14)
        wam_state.last_wm_grip_prob = [round(float(x), 3) for x in wm_info["pred_grip_transition_prob"][0]]
        return chunk_np

    def _eval_tactile_reflex_25hz(
        self,
        obs: _V7Obs,
        ws: WAMExecutionState,
        q_l_ref: np.ndarray,
        g_l_ref: float,
        q_r_ref: np.ndarray,
        g_r_ref: float,
        dt_s: float,
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Run 25 Hz canonical 16D ContactObserver + 463,634-param Mini-TWM + Residual PPO on both arms."""
        sess = self.session
        slips = [0.0, 0.0]
        dg_ppos = [0.0, 0.0]
        for arm_i, (side, q_meas, g_obs, q_cmd_w, g_cmd_w, reflex) in enumerate(
            (
                ("left", obs.left.q, obs.left.grip_pos, q_l_ref, g_l_ref, self.reflex_left),
                ("right", obs.right.q, obs.right.grip_pos, q_r_ref, g_r_ref, self.reflex_right),
            )
        ):
            fk_meas = fk_x5a_world(side, q_meas)["tcp"]
            p_meas, R_meas = fk_meas[:3, 3], fk_meas[:3, :3]
            p_prev_cmd = fk_x5a_world(side, sess.last_cmd_q[side])["tcp"][:3, 3]
            c_obs = sess.contact_observers[side].observe(
                q=q_meas,
                q_target=sess.last_cmd_q[side],
                grip_pos=float(g_obs),
                grip_target=float(sess.last_cmd_grip[side]),
                p_tcp=p_meas,
                p_target=p_prev_cmd,
                dt_s=dt_s,
            )
            desc = c_obs.descriptor
            sess.last_force_n[side] = float(desc.normal_force_total)
            ws.max_force_n = max(ws.max_force_n, float(desc.normal_force_total))

            fk_des = fk_x5a_world(side, q_cmd_w)["tcp"]
            nom_delta = np.concatenate(
                [fk_des[:3, 3] - p_meas, log_so3(fk_des[:3, :3] @ R_meas.T)]
            ).astype(np.float32)

            dummy_cmd = SkillCommand(
                cmd_id=f"{ws.mode}_{side}",
                skill_name=ws.mode,
                waypoints=[],
                o_grasp_compact=np.array([0.04, 0.04, 0.04, 0.6], dtype=np.float32),
                target_obj_pos=fk_des[:3, 3].copy(),
                enable_ppo_residual=bool(self.enable_ppo_residual and g_cmd_w < 0.45),
                action_mask=ContactObserver.DEFAULT_MASK_NO_FORCE.copy(),
            )
            fb = RobotFeedback(
                timestamp_s=sess.step_count * 0.04,
                q=q_meas,
                dq=np.zeros(6, dtype=np.float64),
                tau=np.zeros(6, dtype=np.float64),
                grip_pos=float(g_obs),
                grip_vel=0.0,
                tactile=desc,
                estop=False,
                object_lifted=bool(g_cmd_w < 0.45 and p_meas[2] > TABLE_Z + 0.03),
                object_height_m=max(0.0, float(p_meas[2] - TABLE_Z)),
            )
            phase_tag = "transport" if g_cmd_w < 0.45 else "approach"
            snap = reflex.step(
                cmd=dummy_cmd,
                p_tcp=p_meas,
                R_tcp=R_meas,
                fb=fb,
                desc=desc,
                nom_delta=nom_delta,
                phase_encoding=np.array([0.5, float(ws.steps_done) / max(ws.horizon_budget, 1)], dtype=np.float32),
                explore_ppo=False,
                phase=phase_tag,
            )
            ws.peak_surprise = max(ws.peak_surprise, float(snap.surprise))
            ws.max_slip_prob = max(ws.max_slip_prob, float(snap.slip_prob))
            ws.gate_modes[snap.gate_mode] = ws.gate_modes.get(snap.gate_mode, 0) + 1
            slips[arm_i] = float(snap.slip_prob)
            if self.enable_ppo_residual and g_cmd_w < 0.45 and snap.slip_prob > 0.35:
                dg_ppos[arm_i] = min(0.0, float(snap.gate_scale * snap.delta_a[6] * 0.05) - 0.03 * float(snap.slip_prob))
        return (slips[0], slips[1]), (dg_ppos[0], dg_ppos[1])

    def _step_active_wam_tick(self, fresh_obs: bool = True) -> Tuple[Dict[str, np.ndarray], bool]:
        """Execute 1 control tick of `wam_memory` or `wam_flash` (5B Wan-DynamicMoT primary or CausalWAM fallback) + 463k Tactile Gate."""
        sess = self.session
        ws = sess.active_wam
        obs = sess.last_obs
        assert ws is not None and obs is not None

        p_l_now = fk_x5a_world("left", obs.left.q)["tcp"][:3, 3]
        p_r_now = fk_x5a_world("right", obs.right.q)["tcp"][:3, 3]
        if ws.start_tcp_left is None or ws.start_tcp_right is None:
            ws.start_tcp_left = p_l_now.copy()
            ws.start_tcp_right = p_r_now.copy()
            if self.wan_wam is not None:
                ls0 = self.wan_wam.latch_stats()
                ws.start_latch_total = int(ls0.get("n_latch", 0)) + int(ls0.get("n_release", 0))
        else:
            disp_now = max(float(np.linalg.norm(p_l_now - ws.start_tcp_left)), float(np.linalg.norm(p_r_now - ws.start_tcp_right)))
            ws.max_tcp_disp_m = max(ws.max_tcp_disp_m, disp_now)

        # Primary v9.0 Engine: Pretrained 5B Wan-DynamicMoT WAM + Best-of-K Tactile/CBF Selection + ContactLatch + PolicyIK
        if self.wan_wam is not None:
            slips, dg_ppos = self._eval_tactile_reflex_25hz(
                obs=obs,
                ws=ws,
                q_l_ref=sess.last_cmd_q["left"],
                g_l_ref=sess.last_cmd_grip["left"],
                q_r_ref=sess.last_cmd_q["right"],
                g_r_ref=sess.last_cmd_grip["right"],
                dt_s=0.04,
            )
            act_dict = self.wan_wam.step_action(slip_probs=slips, ppo_grip_deltas=dg_ppos)
            q_l_cmd = np.asarray(act_dict["left_arm_joint_state"], dtype=np.float64).reshape(6)
            q_r_cmd = np.asarray(act_dict["right_arm_joint_state"], dtype=np.float64).reshape(6)
            g_l_des = float(act_dict["left_ee_joint_state"][0])
            g_r_des = float(act_dict["right_ee_joint_state"][0])

            clr_now, _ = self.bimanual.min_cross_arm_clearance(q_l_cmd, q_r_cmd)
            ws.min_cross_arm_mm = min(ws.min_cross_arm_mm, float(clr_now) * 1000.0)

            dq_step = max(
                float(np.max(np.abs(q_l_cmd - sess.last_cmd_q["left"]))),
                float(np.max(np.abs(q_r_cmd - sess.last_cmd_q["right"]))),
            )
            both_at_home_open = (
                float(np.max(np.abs(q_l_cmd - HOME_Q))) < 0.16
                and float(np.max(np.abs(q_r_cmd - HOME_Q))) < 0.16
                and g_l_des > 0.78
                and g_r_des > 0.78
            )
            if dq_step < 0.003 and both_at_home_open:
                ws.still_counter += 1
            else:
                ws.still_counter = 0
            # Require actual manipulation excursion (> 6 cm) before early_settled can fire,
            # so passive-observation openings at HOME_Q (demonstrator / conveyor) are never cut off!
            if ws.steps_done >= 120 and ws.max_tcp_disp_m > 0.06 and ws.still_counter >= 40:
                ws.early_settled = True

            # Real-time 6.0-second (150-step) sliding-window physical deadlock detector (away from HOME_Q only):
            # catches stuck contacts quickly for RSI `wam_flash` without ever firing during passive HOME_Q wait or pouring.
            ls_now = self.wan_wam.latch_stats()
            latch_tot_now = int(ls_now.get("n_latch", 0)) + int(ls_now.get("n_release", 0))
            ws.win_tcp_l.append(p_l_now.copy())
            ws.win_tcp_r.append(p_r_now.copy())
            ws.win_q_lr.append(np.concatenate([obs.left.q, obs.right.q]))
            ws.win_latch.append(latch_tot_now)
            if len(ws.win_tcp_l) == 150 and (ws.steps_done % 5 == 0) and not both_at_home_open:
                both_meas_home = (
                    float(np.max(np.abs(obs.left.q - HOME_Q))) < 0.18
                    and float(np.max(np.abs(obs.right.q - HOME_Q))) < 0.18
                )
                if not both_meas_home and ws.win_latch[-1] == ws.win_latch[0]:
                    arr_l = np.asarray(ws.win_tcp_l)
                    arr_r = np.asarray(ws.win_tcp_r)
                    arr_q = np.asarray(ws.win_q_lr)
                    span_tcp = max(
                        float(np.linalg.norm(arr_l.max(axis=0) - arr_l.min(axis=0))),
                        float(np.linalg.norm(arr_r.max(axis=0) - arr_r.min(axis=0))),
                    )
                    span_q = float(np.max(arr_q.max(axis=0) - arr_q.min(axis=0)))
                    if span_tcp < 0.012 and span_q < 0.035:
                        ws.early_stalled = True

            sess.last_cmd_q["left"] = q_l_cmd.copy()
            sess.last_cmd_q["right"] = q_r_cmd.copy()
            sess.last_cmd_grip["left"] = g_l_des
            sess.last_cmd_grip["right"] = g_r_des

            ws.steps_done += 1
            sess.step_count += 1
            done = ws.aborted or ws.early_settled or ws.early_stalled or (ws.steps_done >= ws.horizon_budget)
            return act_dict, done

        if ws.current_chunk is None or ws.chunk_cursor >= min(ws.replan_interval, len(ws.current_chunk)):
            new_chunk = self._query_causal_wam(obs, ws)
            ws.current_chunk = new_chunk
            ws.chunk_cursor = 0
            ws.ensemble_chunks.append((ws.steps_done, new_chunk))
            if len(ws.ensemble_chunks) > 5:
                ws.ensemble_chunks = ws.ensemble_chunks[-5:]

        # ACT Exponential Temporal Ensembling across overlapping `H`-step absolute joint predictions
        s_now = ws.steps_done
        arm_sum = np.zeros(12, dtype=np.float64)
        w_sum = 0.0
        latest_grip = ws.current_chunk[min(ws.chunk_cursor, len(ws.current_chunk) - 1), [6, 13]]
        for idx_c, (s_start, c_arr) in enumerate(ws.ensemble_chunks):
            off = s_now - s_start
            if 0 <= off < len(c_arr):
                age_rank = len(ws.ensemble_chunks) - 1 - idx_c  # 0 = newest, 1 = previous, ...
                w = math.exp(-0.35 * float(age_rank))
                arm_sum += w * c_arr[off, ARM_INDICES].astype(np.float64)
                w_sum += w
                if age_rank == 0:
                    latest_grip = c_arr[off, [6, 13]]

        ws.chunk_cursor += 1
        if w_sum > 1e-8:
            arm_ens = arm_sum / w_sum
        else:
            arm_ens = ws.current_chunk[min(ws.chunk_cursor - 1, len(ws.current_chunk) - 1), ARM_INDICES].astype(np.float64)

        q_l_des = arm_ens[:6]
        q_r_des = arm_ens[6:12]
        g_l_des = float(np.clip(latest_grip[0], 0.0, 1.0))
        g_r_des = float(np.clip(latest_grip[1], 0.0, 1.0))

        # Snap binary-ish gripper extremes cleanly so gripper_eps=0.2 feedback closes firmly on objects
        if g_l_des < 0.12:
            g_l_des = 0.0
        elif g_l_des > 0.88:
            g_l_des = 1.0
        if g_r_des < 0.12:
            g_r_des = 0.0
        elif g_r_des > 0.88:
            g_r_des = 1.0

        # 25 Hz Fast-Loop 463,634-parameter Mini-TWM + Residual PPO Tactile Slip & Contact Gate
        if fresh_obs:
            _, dg_ppos = self._eval_tactile_reflex_25hz(
                obs=obs,
                ws=ws,
                q_l_ref=q_l_des,
                g_l_ref=g_l_des,
                q_r_ref=q_r_des,
                g_r_ref=g_r_des,
                dt_s=0.04 * max(1, self.wam_micro_chunk_steps),
            )
            if dg_ppos[0] < 0.0:
                g_l_des = float(np.clip(g_l_des + dg_ppos[0], 0.0, 1.0))
            if dg_ppos[1] < 0.0:
                g_r_des = float(np.clip(g_r_des + dg_ppos[1], 0.0, 1.0))

        # Rate-limit per-step joint velocity to safe physical ARX X5A bound (0.22 rad/tick) & check true link-body collision
        q_l_cmd = sess.last_cmd_q["left"] + np.clip(q_l_des - sess.last_cmd_q["left"], -0.22, 0.22)
        q_r_cmd = sess.last_cmd_q["right"] + np.clip(q_r_des - sess.last_cmd_q["right"], -0.22, 0.22)
        clr_now, _ = self.bimanual.min_cross_arm_clearance(q_l_cmd, q_r_cmd)
        ws.min_cross_arm_mm = min(ws.min_cross_arm_mm, float(clr_now) * 1000.0)
        if float(clr_now) < -0.028:
            # True physical cross-arm link collision (allowing bimanual gripper handovers down to -28mm padded capsule!)
            q_l_cmd = obs.left.q.copy()
            q_r_cmd = obs.right.q.copy()
            ws.aborted = True
            ws.abort_reason = f"Cross-arm physical collision guard triggered (clearance={clr_now*1000:.1f}mm < -28mm)"

        # Only settle early if BOTH arms have naturally returned to HOME_Q with open grippers and stayed still for 32 ticks!
        dq_step = max(
            float(np.max(np.abs(q_l_cmd - sess.last_cmd_q["left"]))),
            float(np.max(np.abs(q_r_cmd - sess.last_cmd_q["right"]))),
        )
        both_at_home_open = (
            float(np.max(np.abs(q_l_cmd - HOME_Q))) < 0.16
            and float(np.max(np.abs(q_r_cmd - HOME_Q))) < 0.16
            and g_l_des > 0.78
            and g_r_des > 0.78
        )
        if dq_step < 0.003 and both_at_home_open:
            ws.still_counter += 1
        else:
            ws.still_counter = 0
        if ws.steps_done >= 96 and ws.max_tcp_disp_m > 0.06 and ws.still_counter >= 32:
            ws.early_settled = True

        sess.last_cmd_q["left"] = q_l_cmd.copy()
        sess.last_cmd_q["right"] = q_r_cmd.copy()
        sess.last_cmd_grip["left"] = g_l_des
        sess.last_cmd_grip["right"] = g_r_des

        ws.steps_done += 1
        sess.step_count += 1
        done = ws.aborted or ws.early_settled or (ws.steps_done >= ws.horizon_budget)
        return self._build_action_dict(q_l_cmd, g_l_des, q_r_cmd, g_r_des), done

    def _finalize_wam_verify(self) -> None:
        sess = self.session
        ws = sess.active_wam
        obs = sess.last_obs
        if ws is None or obs is None:
            return
        hold_l, gap_l = gripper_holding_object(obs.left.grip_pos, sess.last_cmd_grip["left"])
        hold_r, gap_r = gripper_holding_object(obs.right.grip_pos, sess.last_cmd_grip["right"])
        fk_l = fk_x5a_world("left", obs.left.q)["tcp"][:3, 3]
        fk_r = fk_x5a_world("right", obs.right.q)["tcp"][:3, 3]
        both_home = (
            float(np.max(np.abs(obs.left.q - HOME_Q))) < 0.18
            and float(np.max(np.abs(obs.right.q - HOME_Q))) < 0.18
        )
        latch_info: Dict[str, Any] = {}
        latch_delta = 0
        if self.wan_wam is not None:
            latch_info = self.wan_wam.latch_stats()
            latch_total = int(latch_info.get("n_latch", 0)) + int(latch_info.get("n_release", 0))
            latch_delta = latch_total - ws.start_latch_total
        stalled = bool(ws.early_stalled or (ws.steps_done >= 80 and ws.max_tcp_disp_m < 0.015 and latch_delta == 0 and not both_home))
        sess.last_verify_report = {
            "skill": ws.mode,
            "focus_hint": ws.focus_hint,
            "ticks": ws.steps_done,
            "early_settled": ws.early_settled,
            "aborted": ws.aborted,
            "abort_reason": ws.abort_reason,
            "max_tcp_travel_m": round(float(ws.max_tcp_disp_m), 4),
            "stalled_away_from_home": stalled,
            "min_cross_arm_mm": round(ws.min_cross_arm_mm if ws.min_cross_arm_mm < 900 else 300.0, 1),
            "tactile_peak_surprise": round(ws.peak_surprise, 3),
            "tactile_max_slip_prob": round(ws.max_slip_prob, 3),
            "tactile_max_force_N": round(ws.max_force_n, 2),
            "wm_pred_grip_transition_prob": ws.last_wm_grip_prob,
            "contact_latch": latch_info,
            "wan_chunk_selection": dict(self.wan_wam.last_chunk_metrics) if self.wan_wam is not None else {},
            "left_holding": hold_l,
            "left_gap_mm": round(gap_l * 1000.0, 1),
            "left_tcp_xyz": [round(float(v), 3) for v in fk_l],
            "right_holding": hold_r,
            "right_gap_mm": round(gap_r * 1000.0, 1),
            "right_tcp_xyz": [round(float(v), 3) for v in fk_r],
        }
        if ws.aborted:
            sess.failed_attempts.append(ws.abort_reason)
        elif stalled:
            sess.failed_attempts.append(
                f"{ws.mode} stalled away from home (<15mm TCP travel over {ws.steps_done} steps) — invoke wam_flash for fresh multi-modal RSI recovery"
            )
        sess.active_wam = None

    # ------------------------------------------------------------------
    # Geometric & Active-Perception Fast-Loop Execution (Upgraded Brisk Timing)
    # ------------------------------------------------------------------
    @staticmethod
    def _geodesic_tilt_rotation(R_base: np.ndarray, pitch_deg: float, rad_yaw_deg: float) -> np.ndarray:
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
        return (np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)) @ R_base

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
                worst = max(worst, sc.pos_err_m if sc.collision_free else 1.0)
            return worst

        best_R = R_req
        best_err = _eval_rot(R_req)
        if best_err <= 0.008:
            return best_R, best_err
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
        """Advance an active geometric/perception skill by 1 tick (25 Hz)."""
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
                    sol = self.bimanual.solve_ik_pose(
                        arm=seg.arm,  # type: ignore[arg-type]
                        p_des=seg.p_target,
                        R_des=seg.R_target,
                        q_left_init=seg.q_start_left.copy(),
                        q_right_init=seg.q_start_right.copy(),
                        max_iters=90,
                        pos_tol_m=0.002,
                    )
                    if sol.collision_free and sol.pos_err_m < 0.035:
                        seg.q_goal_solved = sol.q.copy()
                        sk.ik_max_err_mm = max(sk.ik_max_err_mm, sol.pos_err_m * 1000.0)
                    else:
                        neutral_seed = np.array([0.0, 0.75, 1.15, -0.45, 0.0, 0.0], dtype=np.float64)
                        sol2 = self.bimanual.solve_ik_pose(
                            arm=seg.arm,  # type: ignore[arg-type]
                            p_des=seg.p_target,
                            R_des=seg.R_target,
                            q_left_init=(neutral_seed if seg.arm == "left" else seg.q_start_left),
                            q_right_init=(neutral_seed if seg.arm == "right" else seg.q_start_right),
                            max_iters=90,
                            pos_tol_m=0.002,
                        )
                        if sol2.collision_free and sol2.pos_err_m < 0.045:
                            seg.q_goal_solved = sol2.q.copy()
                            sk.ik_max_err_mm = max(sk.ik_max_err_mm, sol2.pos_err_m * 1000.0)

        frac = _min_jerk(float(seg.tick + 1) / float(max(seg.n_ticks, 1)))
        q_l_cmd = sess.last_cmd_q["left"].copy()
        q_r_cmd = sess.last_cmd_q["right"].copy()
        g_l_cmd = sess.last_cmd_grip["left"] if seg.grip_left is None else float(seg.grip_left)
        g_r_cmd = sess.last_cmd_grip["right"] if seg.grip_right is None else float(seg.grip_right)

        if seg.kind == "hold":
            q_l_cmd = q_l_meas.copy()
            q_r_cmd = q_r_meas.copy()
        elif seg.kind == "gripper":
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
            g_tgt_arm = g_l_cmd if arm == "left" else g_r_cmd
            p_ref = _clamp_workspace(p_nom, min_z=TABLE_Z + 0.005)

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
                if float(clr) >= 0.015:
                    if arm == "left":
                        q_l_cmd = q_next
                    else:
                        q_r_cmd = q_next
            else:
                q_seed = sess.last_cmd_q[arm]
                sol_step = self.bimanual.solve_ik_pose(
                    arm=arm,  # type: ignore[arg-type]
                    p_des=p_ref,
                    R_des=R_nom,
                    q_left_init=(q_seed if arm == "left" else q_l_meas),
                    q_right_init=(q_seed if arm == "right" else q_r_meas),
                    max_iters=35,
                    pos_tol_m=0.0012,
                )
                dq_lim = 0.13 if (g_tgt_arm < 0.25 or seg.phase in ("lift", "transport", "place", "insert")) else 0.18
                if sol_step.collision_free and sol_step.pos_err_m < 0.025:
                    q_next = q_seed + np.clip(sol_step.q - q_seed, -dq_lim, dq_lim)
                    if arm == "left":
                        q_l_cmd = q_next
                    else:
                        q_r_cmd = q_next

        clr_now, _ = self.bimanual.min_cross_arm_clearance(q_l_cmd, q_r_cmd)
        sk.min_cross_arm_mm = min(sk.min_cross_arm_mm, float(clr_now) * 1000.0)
        sess.last_cmd_q["left"] = q_l_cmd.copy()
        sess.last_cmd_q["right"] = q_r_cmd.copy()
        sess.last_cmd_grip["left"] = g_l_cmd
        sess.last_cmd_grip["right"] = g_r_cmd

        seg.tick += 1
        sk.ticks_executed += 1
        sess.step_count += 1
        if self.wan_wam is not None and fresh_obs:
            self.wan_wam.record_passive_step()

        if seg.tick >= seg.n_ticks:
            settled = True
            if (
                seg.kind == "cartesian"
                and seg.arm in ("left", "right")
                and seg.p_target is not None
                and seg.phase in ("descend", "place", "insert")
                and seg.tick < seg.n_ticks + 6
            ):
                q_m = q_l_meas if seg.arm == "left" else q_r_meas
                p_m = fk_x5a_world(seg.arm, q_m)["tcp"][:3, 3]
                if float(np.linalg.norm(p_m - seg.p_target)) > 0.005:
                    settled = False
            if settled:
                sk.seg_idx += 1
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
                                n_ticks=8,
                                grip_left=(1.0 if seg.arm == "left" else None),
                                grip_right=(1.0 if seg.arm == "right" else None),
                                enable_residual=False,
                                allow_abort=False,
                            )
                        )
        done = sk.seg_idx >= len(sk.segments)
        return self._build_action_dict(q_l_cmd, g_l_cmd, q_r_cmd, g_r_cmd), done

    def _finalize_skill_verify(self) -> None:
        sess = self.session
        sk = sess.active_skill
        obs = sess.last_obs
        if sk is None or obs is None:
            return
        arm = sk.arm if sk.arm in ("left", "right") else "left"
        hold_l, gap_l = gripper_holding_object(obs.left.grip_pos, sess.last_cmd_grip["left"])
        hold_r, gap_r = gripper_holding_object(obs.right.grip_pos, sess.last_cmd_grip["right"])
        verify: Dict[str, Any] = {
            "skill": sk.skill_name,
            "arm": sk.arm,
            "ticks": sk.ticks_executed,
            "aborted": sk.aborted,
            "ik_max_err_mm": round(sk.ik_max_err_mm, 2),
            "min_cross_arm_mm": round(sk.min_cross_arm_mm if sk.min_cross_arm_mm < 900 else 300.0, 1),
            "left_holding": hold_l,
            "left_gap_mm": round(gap_l * 1000.0, 1),
            "right_holding": hold_r,
            "right_gap_mm": round(gap_r * 1000.0, 1),
        }
        if sk.skill_name == "pick":
            picked_ok = hold_l if arm == "left" else hold_r
            verify["grasp_verified"] = picked_ok
            if not picked_ok:
                sess.last_cmd_grip[arm] = 1.0
                sess.failed_attempts.append(f"pick({arm}) empty jaws after lift")
        sess.last_verify_report = verify
        sess.active_skill = None

    # ------------------------------------------------------------------
    # Slow-Loop Multimodal Inner Agent (`qwen3.8-max-0902`) & Skill Compiler
    # ------------------------------------------------------------------
    def _resolve_target_xyz(
        self,
        params: Dict[str, Any],
        cams: Dict[str, CameraModel],
        uv_key: str = "head_uv",
        xyz_key: str = "target_xyz",
        default_z: float = TABLE_Z + 0.022,
    ) -> Optional[Tuple[np.ndarray, str]]:
        z_m = float(params.get("z_m", default_z))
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
                return _clamp_workspace(tri.point_world), f"triangulated({','.join(used_cams)})"
        xyz = params.get(xyz_key)
        if isinstance(xyz, (list, tuple)) and len(xyz) == 3:
            return _clamp_workspace(np.asarray(xyz, dtype=np.float64)), "explicit_xyz"
        h_uv = params.get(uv_key)
        if isinstance(h_uv, (list, tuple)) and len(h_uv) == 2 and "cam_head" in cams:
            pt = cams["cam_head"].backproject_to_plane(float(h_uv[0]), float(h_uv[1]), z_plane=z_m)
            if pt is not None:
                return _clamp_workspace(pt), "head_backproj"
        oid = params.get("object_id")
        if isinstance(oid, str) and oid in self.session.tracked_objects:
            return _clamp_workspace(self.session.tracked_objects[oid]), f"memory({oid})"
        return None

    def _compile_decision(self, decision: Dict[str, Any], cams: Dict[str, CameraModel]) -> None:
        """Compile Inner-Agent JSON decision into either `sess.active_wam` or `sess.active_skill`."""
        sess = self.session
        obs = sess.last_obs
        assert obs is not None

        if isinstance(decision.get("memory_notes"), str) and decision["memory_notes"].strip():
            sess.memory_notes = decision["memory_notes"].strip()[:2400]

        rec_objs = decision.get("record_objects")
        if isinstance(rec_objs, list):
            for item in rec_objs[:16]:
                if isinstance(item, dict) and item.get("id"):
                    res = self._resolve_target_xyz(item, cams, default_z=TABLE_Z + 0.022)
                    if res is not None:
                        sess.tracked_objects[str(item["id"])[:32]] = res[0]

        skill = str(decision.get("skill", "wam_memory" if self.has_any_wam else "observe_wait")).strip().lower()
        params = decision.get("params") if isinstance(decision.get("params"), dict) else {}

        # When 5B Wan-DynamicMoT WAM is active, official RoboDojo eval_env auto-terminates immediately upon
        # reward > 0.999 (`is_episode_end()`). Thus setting `sess.finished = True` (permanent arm freeze)
        # or interrupting closed-loop 5B WAM with coarse monocular 2D back-projected geometry is strictly harmful.
        if self.wan_wam is not None:
            hold_l, _ = gripper_holding_object(obs.left.grip_pos, sess.last_cmd_grip["left"])
            hold_r, _ = gripper_holding_object(obs.right.grip_pos, sess.last_cmd_grip["right"])
            lat = self.wan_wam.latch_stats().get("latched", [0, 0])
            wan_latched = bool(any(lat))
            inst_all = f"{sess.instruction} {sess.detailed_instruction}".lower()
            demo_ends_home = bool((sess.episode_demo_brief or {}).get("demo_ends_at_home", False))
            wants_home = demo_ends_home or any(k in inst_all for k in ("return", "initial pose", "home", "back"))
            arms_home = (
                float(np.max(np.abs(obs.left.q - HOME_Q))) < 0.16
                and float(np.max(np.abs(obs.right.q - HOME_Q))) < 0.16
                and float(obs.left.grip_pos) > 0.78
                and float(obs.right.grip_pos) > 0.78
            )
            stalled_prev = bool(
                sess.last_verify_report.get("stalled_away_from_home", False)
                or sess.last_verify_report.get("aborted", False)
            )
            settled_prev = bool(sess.last_verify_report.get("early_settled", False))

            # Strictly non-disruptive WAM orchestration:
            # 1) Never permanently freeze (`sess.finished = True`) before simulator `is_episode_end()`.
            # 2) Never interrupt active WAM motion with open-loop `return_home` or `wam_flash` coherence flush!
            #    - `wam_flash` (RSI seed-branch shift) triggers ONLY on verified physical stall/abort (`stalled_prev`).
            #    - `return_home` triggers ONLY when `wants_home` is true, arms are empty & away from HOME_Q,
            #      WAM has already stopped moving (`stalled_prev or settled_prev`), and `step_count >= 450`.
            req_h = params.get("horizon_steps", 360)
            try:
                h_val = int(req_h)
            except (TypeError, ValueError):
                h_val = 360
            if skill not in ("wam_memory", "wam_flash"):
                h_val = 360

            if (
                skill in ("finish", "return_home")
                and wants_home
                and (stalled_prev or settled_prev)
                and not arms_home
                and not (hold_l or hold_r or wan_latched)
                and sess.step_count >= 450
                and sess.last_compiled_skill != "return_home"
            ):
                skill = "return_home"
                params = {"arm": "both", "open_grippers": True}
            elif stalled_prev:
                skill = "wam_flash"
                params = {
                    "horizon_steps": int(np.clip(h_val, 8, 560)),
                    "focus_hint": str(params.get("focus_hint", "RSI multi-modal stall recovery")),
                }
            else:
                skill = "wam_memory"
                params = {
                    "horizon_steps": int(np.clip(h_val, 8, 560)),
                    "focus_hint": str(params.get("focus_hint", "")),
                }
            sess.last_compiled_skill = skill
        elif skill == "finish":
            inst_all = f"{sess.instruction} {sess.detailed_instruction}".lower()
            demo_ends_home = bool((sess.episode_demo_brief or {}).get("demo_ends_at_home", False))
            wants_home = demo_ends_home or any(k in inst_all for k in ("return", "initial pose", "home", "back"))
            arms_home = (
                float(np.max(np.abs(obs.left.q - HOME_Q))) < 0.16
                and float(np.max(np.abs(obs.right.q - HOME_Q))) < 0.16
                and float(obs.left.grip_pos) > 0.78
                and float(obs.right.grip_pos) > 0.78
            )
            if wants_home and not arms_home:
                skill = "return_home"
                params = {"arm": "both", "open_grippers": True}
            else:
                sess.finished = True
                sess.finish_summary = str(params.get("summary", decision.get("observation_summary", "done")))
                sess.last_compiled_skill = "finish"
                return

        # WAM Skills (`wam_memory` & `wam_flash`) — return control to Inner Agent after `horizon_steps`!
        if skill in ("wam_memory", "wam_flash"):
            if self.has_any_wam:
                default_h = 320 if self.wan_wam is not None else 260
                budget = int(np.clip(int(params.get("horizon_steps", default_h)), 8, 560))
                hint = str(params.get("focus_hint", "")).strip()[:160]
                if self.wan_wam is not None:
                    if skill == "wam_flash":
                        self.wan_wam.trigger_flash_recovery()
                    else:
                        self.wan_wam.resume_memory_mode()
                sess.contact_observers["left"].reset()
                sess.contact_observers["right"].reset()
                sess.active_wam = WAMExecutionState(
                    mode=skill,
                    use_memory=(skill == "wam_memory"),
                    horizon_budget=budget,
                    focus_hint=hint,
                    replan_interval=self.wam_replan_steps,
                )
                return
            skill = "observe_wait"

        if skill == "observe_wait":
            n_steps = int(np.clip(int(params.get("steps", 30)), 1, 120))
            sess.active_skill = SkillExecutionState(
                skill_name="observe_wait",
                arm="both",
                params=params,
                segments=[MotionSegment(kind="hold", arm="both", phase="wait", n_ticks=n_steps)],
            )
            return

        if skill == "triangulate_and_record":
            oid = str(params.get("object_id", "point_0"))[:32]
            res = self._resolve_target_xyz(params, cams)
            if res is not None:
                sess.tracked_objects[oid] = res[0]
            sess.active_skill = SkillExecutionState(
                "triangulate_and_record", "both", params, [MotionSegment("hold", "both", "wait", 1)]
            )
            return

        if skill == "return_home":
            arm_sel = str(params.get("arm", "both")).lower()
            open_g = bool(params.get("open_grippers", True))
            segs: List[MotionSegment] = []
            for side in (("left", "right") if arm_sel == "both" else (arm_sel,)):
                if side not in ("left", "right"):
                    continue
                q_s = obs.left.q if side == "left" else obs.right.q
                fk_s = fk_x5a_world(side, q_s)["tcp"]
                if fk_s[2, 3] < TABLE_Z + 0.14 and float(np.linalg.norm(q_s - HOME_Q)) > 0.25:
                    p_lift = fk_s[:3, 3].copy()
                    p_lift[2] = max(p_lift[2] + 0.10, TABLE_Z + 0.17)
                    segs.append(
                        MotionSegment(
                            "cartesian",
                            side,
                            "retract",
                            10,
                            _clamp_workspace(p_lift),
                            fk_s[:3, :3].copy(),
                            grip_left=(1.0 if (open_g and side == "left") else None),
                            grip_right=(1.0 if (open_g and side == "right") else None),
                            allow_abort=False,
                        )
                    )
            if open_g:
                segs.append(
                    MotionSegment(
                        "gripper",
                        arm_sel,
                        "retract",
                        6,
                        grip_left=(1.0 if arm_sel in ("both", "left") else None),
                        grip_right=(1.0 if arm_sel in ("both", "right") else None),
                    )
                )
            segs.append(
                MotionSegment(
                    "joint",
                    arm_sel,
                    "retract",
                    16,
                    q_target_left=(HOME_Q.copy() if arm_sel in ("both", "left") else None),
                    q_target_right=(HOME_Q.copy() if arm_sel in ("both", "right") else None),
                    grip_left=(1.0 if (open_g and arm_sel in ("both", "left")) else None),
                    grip_right=(1.0 if (open_g and arm_sel in ("both", "right")) else None),
                )
            )
            sess.active_skill = SkillExecutionState("return_home", arm_sel, params, segs)
            return

        resolved = self._resolve_target_xyz(params, cams, default_z=TABLE_Z + 0.022)
        arm = str(params.get("arm", "")).lower()
        if arm not in ("left", "right"):
            arm = ("left" if resolved[0][0] < 0.0 else "right") if resolved is not None else "left"

        pitch = float(params.get("pitch_deg", 90.0))
        yaw = float(params.get("yaw_deg", 0.0))
        roll = float(params.get("roll_deg", 0.0))
        if resolved is not None:
            p_aux_chk = _clamp_workspace(resolved[0] + np.array([0.0, 0.0, 0.10]))
            R_des, _ = self._select_reachable_rotation(arm, resolved[0], pitch, yaw, roll, obs.left.q, obs.right.q, p_aux=p_aux_chk)
        else:
            R_des = grasp_tcp_rotation(pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll)

        def _gk(val: Optional[float]) -> Dict[str, Optional[float]]:
            return {"grip_left": val} if arm == "left" else {"grip_right": val}

        if skill == "set_gripper":
            opening = float(np.clip(float(params.get("opening", 1.0)), 0.0, 1.0))
            sess.active_skill = SkillExecutionState(
                "set_gripper", arm, params, [MotionSegment("gripper", arm, "grasp", 10, **_gk(opening))]
            )
            return

        if skill == "rotate_wrist":
            delta_rad = math.radians(float(params.get("delta_roll_deg", 90.0)))
            q_tgt = (obs.left.q if arm == "left" else obs.right.q).copy()
            q_tgt[5] = float(np.clip(q_tgt[5] + delta_rad, JOINT_LIMITS_LOW[5], JOINT_LIMITS_HIGH[5]))
            sess.active_skill = SkillExecutionState(
                "rotate_wrist",
                arm,
                params,
                [
                    MotionSegment(
                        "joint",
                        arm,
                        "insert",
                        14,
                        q_target_left=(q_tgt if arm == "left" else None),
                        q_target_right=(q_tgt if arm == "right" else None),
                    )
                ],
            )
            return

        if skill == "inspect_point" and resolved is not None:
            p_base = resolved[0]
            h_above = float(np.clip(float(params.get("height_above_m", 0.15)), 0.08, 0.26))
            p_view = _clamp_workspace(p_base + np.array([0.0, 0.0, h_above]))
            carrying = sess.last_cmd_grip[arm] < 0.25
            R_view, _ = self._select_reachable_rotation(arm, p_view, 90.0 if carrying else pitch, yaw, roll, obs.left.q, obs.right.q)
            sess.active_skill = SkillExecutionState(
                "inspect_point",
                arm,
                {**params, "resolved": p_base.round(4).tolist()},
                [MotionSegment("cartesian", arm, "transport" if carrying else "approach", 16, p_view, R_view)],
            )
            return

        if skill == "pick" and resolved is not None:
            p_obj = resolved[0]
            app_h = float(np.clip(float(params.get("approach_height_m", 0.10)), 0.05, 0.20))
            lift_h = float(np.clip(float(params.get("lift_height_m", 0.12)), 0.06, 0.22))
            close_g = float(np.clip(float(params.get("close_gripper", 0.0)), 0.0, 0.5))
            segs = [
                MotionSegment("cartesian", arm, "approach", 14, _clamp_workspace(p_obj + np.array([0, 0, app_h])), R_des, **_gk(1.0)),
                MotionSegment("cartesian", arm, "descend", 12, _clamp_workspace(p_obj, min_z=TABLE_Z + 0.008), R_des, **_gk(1.0)),
                MotionSegment("gripper", arm, "grasp", 12, **_gk(close_g)),
                MotionSegment("cartesian", arm, "lift", 14, _clamp_workspace(p_obj + np.array([0, 0, lift_h])), R_des, **_gk(close_g)),
            ]
            sess.active_skill = SkillExecutionState("pick", arm, {**params, "resolved": p_obj.round(4).tolist()}, segs)
            return

        if skill == "place" and resolved is not None:
            p_tgt = resolved[0]
            app_h = float(np.clip(float(params.get("approach_height_m", 0.10)), 0.05, 0.20))
            ret_h = float(np.clip(float(params.get("retreat_height_m", 0.11)), 0.06, 0.22))
            g_hold = sess.last_cmd_grip[arm]
            segs = [
                MotionSegment("cartesian", arm, "transport", 18, _clamp_workspace(p_tgt + np.array([0, 0, app_h])), R_des, **_gk(g_hold)),
                MotionSegment("cartesian", arm, "place", 14, _clamp_workspace(p_tgt, min_z=TABLE_Z + 0.020), R_des, **_gk(g_hold)),
                MotionSegment("gripper", arm, "place", 8, **_gk(1.0)),
                MotionSegment("cartesian", arm, "retract", 12, _clamp_workspace(p_tgt + np.array([0, 0, ret_h])), R_des, allow_abort=False, **_gk(1.0)),
            ]
            sess.active_skill = SkillExecutionState("place", arm, {**params, "resolved": p_tgt.round(4).tolist()}, segs)
            return

        if skill == "insert" and resolved is not None:
            p_tgt = resolved[0]
            app_h = float(np.clip(float(params.get("approach_height_m", 0.09)), 0.04, 0.18))
            ret_h = float(np.clip(float(params.get("retreat_height_m", 0.11)), 0.06, 0.20))
            release = bool(params.get("release", True))
            g_hold = sess.last_cmd_grip[arm]
            segs = [
                MotionSegment("cartesian", arm, "transport", 18, _clamp_workspace(p_tgt + np.array([0, 0, app_h])), R_des, **_gk(g_hold)),
                MotionSegment("cartesian", arm, "insert", 18, _clamp_workspace(p_tgt, min_z=TABLE_Z + 0.020), R_des, **_gk(g_hold)),
            ]
            if release:
                segs.append(MotionSegment("gripper", arm, "insert", 8, **_gk(1.0)))
                segs.append(MotionSegment("cartesian", arm, "retract", 12, _clamp_workspace(p_tgt + np.array([0, 0, ret_h])), R_des, allow_abort=False, **_gk(1.0)))
            sess.active_skill = SkillExecutionState("insert", arm, {**params, "resolved": p_tgt.round(4).tolist()}, segs)
            return

        if skill == "push_slide":
            rs = self._resolve_target_xyz(params, cams, uv_key="start_head_uv", xyz_key="start_xyz", default_z=TABLE_Z + 0.020)
            re_pt = self._resolve_target_xyz(params, cams, uv_key="end_head_uv", xyz_key="end_xyz", default_z=TABLE_Z + 0.020)
            if rs is not None and re_pt is not None:
                g_push = float(np.clip(float(params.get("gripper", 0.0)), 0.0, 1.0))
                segs = [
                    MotionSegment("cartesian", arm, "approach", 14, _clamp_workspace(rs[0] + np.array([0, 0, 0.09])), R_des, **_gk(g_push)),
                    MotionSegment("cartesian", arm, "descend", 10, rs[0], R_des, **_gk(g_push)),
                    MotionSegment("cartesian", arm, "transport", 18, re_pt[0], R_des, **_gk(g_push)),
                    MotionSegment("cartesian", arm, "retract", 10, _clamp_workspace(re_pt[0] + np.array([0, 0, 0.10])), R_des, allow_abort=False, **_gk(g_push)),
                ]
                sess.active_skill = SkillExecutionState("push_slide", arm, params, segs)
                return

        if skill == "press_point" and resolved is not None:
            p_s = resolved[0]
            depth = float(np.clip(float(params.get("press_depth_m", 0.015)), 0.005, 0.045))
            segs = [
                MotionSegment("cartesian", arm, "approach", 14, _clamp_workspace(p_s + np.array([0, 0, 0.08])), R_des, **_gk(0.0)),
                MotionSegment("cartesian", arm, "insert", 10, _clamp_workspace(p_s - np.array([0, 0, depth]), min_z=TABLE_Z + 0.006), R_des, **_gk(0.0)),
                MotionSegment("cartesian", arm, "retract", 10, _clamp_workspace(p_s + np.array([0, 0, 0.09])), R_des, allow_abort=False, **_gk(0.0)),
            ]
            sess.active_skill = SkillExecutionState("press_point", arm, params, segs)
            return

        if skill == "tilt_pour" and resolved is not None:
            p_pour = resolved[0]
            tilt_deg = float(params.get("tilt_angle_deg", 95.0))
            hold_steps = int(np.clip(int(params.get("hold_steps", 16)), 5, 40))
            g_hold = sess.last_cmd_grip[arm]
            R_up = grasp_tcp_rotation(pitch_deg=15.0, yaw_deg=yaw, roll_deg=roll)
            R_tl = grasp_tcp_rotation(pitch_deg=15.0, yaw_deg=yaw, roll_deg=roll + tilt_deg)
            segs = [
                MotionSegment("cartesian", arm, "transport", 16, p_pour, R_up, **_gk(g_hold)),
                MotionSegment("cartesian", arm, "insert", 14, p_pour, R_tl, **_gk(g_hold)),
                MotionSegment("gripper", arm, "insert", hold_steps, **_gk(g_hold)),
                MotionSegment("cartesian", arm, "retract", 12, p_pour, R_up, allow_abort=False, **_gk(g_hold)),
            ]
            sess.active_skill = SkillExecutionState("tilt_pour", arm, params, segs)
            return

        if skill == "move_tcp" and resolved is not None:
            g_opt = None if params.get("gripper") is None else float(np.clip(float(params["gripper"]), 0.0, 1.0))
            sess.active_skill = SkillExecutionState(
                "move_tcp", arm, params, [MotionSegment("cartesian", arm, "transport", 16, resolved[0], R_des, **_gk(g_opt))]
            )
            return

        # Default fallback: if WAM is available, advance 60 steps with wam_memory; else short observe_wait
        if self.has_any_wam:
            sess.active_wam = WAMExecutionState("wam_memory", True, 96, "", self.wam_replan_steps)
        else:
            sess.active_skill = SkillExecutionState("observe_wait", "both", params, [MotionSegment("hold", "both", "wait", 5)])

    def _run_vlm_turn(self, obs: _V7Obs) -> Tuple[Dict[str, Any], Dict[str, CameraModel]]:
        """Invoke frozen `qwen3.8-max-0902` Inner Agent with live multi-view RGB + EpisodeMemory + Turn-0 Demo Brief."""
        sess = self.session
        assert self.vlm is not None

        # Section 2 Test-Time Official Demo Analysis (computed ONLY after episode has started, wiped on reset()!)
        if not sess.demo_analyzed:
            sess.demo_analyzed = True
            sess.episode_demo_brief, sess.episode_demo_strip = self.demo_grounder.analyze_for_live_episode(
                sess.instruction, sess.detailed_instruction
            )

        cams = self.camera_rig.build_cameras(obs.left.q, obs.right.q, obs.vision_meta)
        fk_l = fk_x5a_world("left", obs.left.q)["tcp"][:3, 3]
        fk_r = fk_x5a_world("right", obs.right.q)["tcp"][:3, 3]

        images: List[Tuple[str, np.ndarray]] = []
        if obs.head_rgb is not None:
            head_ann = annotate_camera_for_vlm(
                obs.head_rgb, cams["cam_head"], tcp_left=fk_l, tcp_right=fk_r, memory_points=None, draw_table_grid=True
            )
            images.append(("cam_head (live 640x480, cyan=10cm table XY grid at z=0.765)", head_ann))

        left_active = float(np.linalg.norm(obs.left.q - HOME_Q)) > 0.18 or sess.vlm_turn == 0
        right_active = float(np.linalg.norm(obs.right.q - HOME_Q)) > 0.18 or sess.vlm_turn == 0
        if obs.left_wrist_rgb is not None and left_active:
            lw_ann = annotate_camera_for_vlm(obs.left_wrist_rgb, cams["cam_left_wrist"], tcp_left=fk_l, memory_points=None)
            images.append(("cam_left_wrist (live 640x480, white DROP=table point under jaws)", lw_ann))
        if obs.right_wrist_rgb is not None and right_active:
            rw_ann = annotate_camera_for_vlm(obs.right_wrist_rgb, cams["cam_right_wrist"], tcp_right=fk_r, memory_points=None)
            images.append(("cam_right_wrist (live 640x480, white DROP=table point under jaws)", rw_ann))

        if sess.vlm_turn == 0 and sess.episode_demo_strip is not None:
            images.append(("official_demo_reference_strip ([START | MID | GOAL] visual reference for current task type — do NOT replay coordinates)", sess.episode_demo_strip))

        hold_l, gap_l = gripper_holding_object(obs.left.grip_pos, sess.last_cmd_grip["left"])
        hold_r, gap_r = gripper_holding_object(obs.right.grip_pos, sess.last_cmd_grip["right"])

        state_block: Dict[str, Any] = {
            "turn": sess.vlm_turn,
            "sim_step": sess.step_count,
            "wam_available": self.has_any_wam,
            "wan_5b_wam_active": bool(self.wan_wam is not None),
            "causal_memory_keyframes_recorded": len(sess.mem_kin_history),
            "left_arm": {
                "tcp_xyz": [round(float(v), 4) for v in fk_l],
                "gripper_obs": round(float(obs.left.grip_pos), 3),
                "holding_object": hold_l,
                "est_gap_mm": round(gap_l * 1000.0, 1),
                "at_home": bool(float(np.max(np.abs(obs.left.q - HOME_Q))) < 0.18),
            },
            "right_arm": {
                "tcp_xyz": [round(float(v), 4) for v in fk_r],
                "gripper_obs": round(float(obs.right.grip_pos), 3),
                "holding_object": hold_r,
                "est_gap_mm": round(gap_r * 1000.0, 1),
                "at_home": bool(float(np.max(np.abs(obs.right.q - HOME_Q))) < 0.18),
            },
            "tracked_objects_world_xyz": {k: [round(float(v), 4) for v in p] for k, p in sess.tracked_objects.items()},
            "memory_notes": sess.memory_notes,
            "last_verify_effect": sess.last_verify_report,
            "recent_rsi_failures": sess.failed_attempts[-4:],
        }
        if sess.episode_demo_brief is not None:
            state_block["test_time_official_demo_brief"] = sess.episode_demo_brief

        prompt = (
            f"=== OFFICIAL TASK INSTRUCTION ===\n{sess.instruction}\n\n"
            + (f"=== OFFICIAL DETAILED DESCRIPTION ===\n{sess.detailed_instruction}\n\n" if sess.detailed_instruction else "")
            + f"=== CURRENT ROBOT & EPISODE MEMORY STATE ===\n{json.dumps(state_block, ensure_ascii=False, indent=2)}\n\n"
            + "Select the next skill (`wam_memory`, `wam_flash`, `observe_wait`, geometric precision tool, `return_home`, or `finish`) and return ONLY valid JSON."
        )

        history = sess.turn_history[-8:]
        t0 = time.perf_counter()
        try:
            decision = self.vlm.infer_json(  # type: ignore[call-arg]
                prompt=prompt,
                images=images,
                system_prompt=self.system_prompt,
                history=history,
                max_tokens=1100,
                max_image_side=640,
            )
        except Exception as exc:
            logger.warning("[TVWLA v8] VLM JSON parse failed (%s); retrying compact JSON.", exc)
            try:
                decision = self.vlm.infer_json(  # type: ignore[call-arg]
                    prompt=prompt + "\n\nCRITICAL: Output ONLY a single valid JSON object `{...}`.",
                    images=images[:1],
                    system_prompt=self.system_prompt,
                    history=history[-2:],
                    max_tokens=900,
                    max_image_side=640,
                )
            except Exception as exc2:
                logger.error("[TVWLA v9] VLM retry failed (%s); using safe fallback.", exc2)
                fallback_skill = "wam_memory" if self.has_any_wam else "observe_wait"
                fallback_params = {"horizon_steps": 240, "focus_hint": ""} if self.has_any_wam else {"steps": 4}
                decision = {
                    "observation_summary": "VLM parse fallback",
                    "memory_notes": sess.memory_notes,
                    "rsi_reflection": f"Recovered via {fallback_skill}: {exc2}",
                    "record_objects": [],
                    "skill": fallback_skill,
                    "params": fallback_params,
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
                        "memory_notes": str(decision.get("memory_notes", ""))[:240],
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

        # 1. Offline / debug closed-loop mode (`EVAL_ENV_TYPE=debug` with `use_vlm=False`)
        if not self.use_vlm or self.vlm is None:
            if self.has_any_wam and os.environ.get("EVAL_ENV_TYPE", "").strip().lower() != "debug":
                if sess.active_wam is None:
                    sess.active_wam = WAMExecutionState("wam_memory", True, 240, "", self.wam_replan_steps)
            else:
                hold = self._hold_action()
                return [hold, hold]

        # 2. Clean termination hold
        if sess.finished:
            return list(self.FINISH_SENTINEL) if self.non_blocking_wait else [self._hold_action()]

        # 3. Collect in-flight slow-loop Inner-Agent decision
        if sess.pending_future is not None:
            if not sess.pending_future.done():
                if self.non_blocking_wait:
                    time.sleep(0.05)
                    return list(self.WAIT_SENTINEL)
                decision, cams = sess.pending_future.result()
            else:
                decision, cams = sess.pending_future.result()
            sess.pending_future = None
            self._compile_decision(decision, cams)
            if sess.finished:
                return list(self.FINISH_SENTINEL) if self.non_blocking_wait else [self._hold_action()]

        # 4. Launch slow-loop Inner-Agent planning turn whenever previous WAM chunk or geometric skill returned control
        if sess.active_wam is None and sess.active_skill is None:
            if sess.vlm_turn >= self.max_vlm_turns:
                if self.wan_wam is not None:
                    sess.active_wam = WAMExecutionState("wam_memory", True, 320, "continue manipulation", self.wam_replan_steps)
                else:
                    sess.finished = True
                    sess.finish_summary = f"Reached max_vlm_turns={self.max_vlm_turns}"
                    return list(self.FINISH_SENTINEL) if self.non_blocking_wait else [self._hold_action()]
            else:
                if self.non_blocking_wait:
                    sess.pending_started_at = time.perf_counter()
                    sess.pending_future = self._executor.submit(self._run_vlm_turn, obs)
                    return list(self.WAIT_SENTINEL)
                decision, cams = self._run_vlm_turn(obs)
                self._compile_decision(decision, cams)
                if sess.finished:
                    return [self._hold_action()]

        # 5A. Execute closed-loop WAM micro-chunk + 25 Hz 463k tactile gate
        if sess.active_wam is not None:
            # When 5B Wan-DynamicMoT WAM is active, execute strictly 1 native 25 Hz step per update_obs
            # so HistoryWindow (stride=25), ContactLatch (probe=4), and PolicyIK receive every 25 Hz frame!
            micro_n = 1 if self.wan_wam is not None else self.wam_micro_chunk_steps
            chunk: List[Dict[str, np.ndarray]] = []
            for ci in range(micro_n):
                act, wam_done = self._step_active_wam_tick(fresh_obs=(ci == 0))
                chunk.append(act)
                if wam_done:
                    self._finalize_wam_verify()
                    break
                if self.wan_wam is None and sess.active_wam is not None and sess.active_wam.chunk_cursor >= sess.active_wam.replan_interval:
                    break
            return chunk if chunk else [self._hold_action()]

        # 5B. Execute geometric / active-perception fast-loop micro-chunk
        if sess.active_skill is not None:
            # When 5B Wan-DynamicMoT WAM is loaded, keep micro_chunk_steps=1 so HistoryWindow records every sim step!
            sk_micro_n = 1 if self.wan_wam is not None else self.micro_chunk_steps
            chunk = []
            for ci in range(sk_micro_n):
                act, sk_done = self._step_active_skill_tick(fresh_obs=(ci == 0))
                chunk.append(act)
                if sk_done:
                    self._finalize_skill_verify()
                    break
                if sess.active_skill is not None and sess.active_skill.seg_idx < len(sess.active_skill.segments):
                    if sess.active_skill.segments[sess.active_skill.seg_idx].tick == 0:
                        break
            return chunk if chunk else [self._hold_action()]

        return [self._hold_action()]

    def get_action_batch(self, env_idx_list: Optional[Sequence[int]] = None) -> List[List[Dict[str, Any]]]:
        n = 1 if env_idx_list is None else len(env_idx_list)
        if n != 1:
            raise NotImplementedError("TVWLA_Harness uses eval_batch=false (1 environment per policy server).")
        return [self.get_action()]


TVWLAHarnessV9Agent = TVWLAHarnessV8Agent
