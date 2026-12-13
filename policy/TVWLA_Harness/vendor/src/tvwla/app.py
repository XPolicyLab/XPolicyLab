"""Composition Root assembling the complete TVWLA v6.5 dual-layer embodied agent."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import List, Optional

from tvwla.config import TVWLAConfig, load_config
from tvwla.embodiment.harness_base import HarnessBase
from tvwla.fast_loop.runtime import FastLoopRuntime
from tvwla.ipc.memory_bus import InProcessIPCBus
from tvwla.ipc.protocol import IPCBus
from tvwla.ipc.zmq_bus import ZmqIPCBus
from tvwla.llm.protocol import VLMClientProtocol
from tvwla.llm.qwen_client import QwenMultimodalClient
from tvwla.llm.rule_fallback import DeterministicFallbackVLM
from tvwla.orchestrator.audit import AuditLogger
from tvwla.orchestrator.nodes import TVWLAGraphNodes, build_tvwla_state_graph
from tvwla.orchestrator.skill_planner import SkillPlanner
from tvwla.orchestrator.task_decomposer import TaskDecomposer
from tvwla.orchestrator.verify import EffectVerifier
from tvwla.robodojo.compliance import CompetitionComplianceGuard, collect_runtime_prompts
from tvwla.schemas.state import HarnessState
from tvwla.sim.env import PhysicsTactileSim
from tvwla.sim.objects import SimObject
from tvwla.tactile.episode_buffer import EpisodeBuffer
from tvwla.tactile.mini_twm import MiniTWM
from tvwla.tactile.residual_ppo import ResidualPPOPolicy
from tvwla.tactile.trainer import OnlineORLTrainer
from tvwla.tools.atomic_skills import AtomicSkillLibrary
from tvwla.tools.auto_calib import AutoCalibTool
from tvwla.tools.online_orl import OnlineORLTool
from tvwla.tools.perceive import PerceiveTool


class TVWLAHarnessApp:
    """High-level entry point wiring Slow Loop (StateGraph) and Fast Loop (Diff-IK + TWM/PPO)."""

    def __init__(
        self,
        cfg: TVWLAConfig,
        sim_object: Optional[SimObject] = None,
        use_live_vlm: bool = False,
        vlm_client: Optional[VLMClientProtocol] = None,
        work_dir: Optional[str | Path] = None,
        explore_ppo: bool = False,
        naive_initial_skill: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.work_dir = Path(work_dir) if work_dir else (cfg.project_root / "outputs")
        self.work_dir.mkdir(parents=True, exist_ok=True)

        # 1. Pure-config embodiment + simulator
        self.harness = HarnessBase.from_config(cfg.embodiment, cfg.project_root)
        self.robot = PhysicsTactileSim(harness=self.harness, target_object=sim_object, seed=seed)

        # 2. <1M trainable fast-loop AI kernel (Mini-TWM + ORL/PPO)
        self.twm = MiniTWM(cfg.tactile_world_model)
        self.ppo = ResidualPPOPolicy(cfg.residual_ppo)
        self.episode_buffer = EpisodeBuffer(trace_dir=self.work_dir / "traces")
        self.trainer = OnlineORLTrainer(
            twm=self.twm,
            ppo=self.ppo,
            twm_cfg=cfg.tactile_world_model,
            ppo_cfg=cfg.residual_ppo,
            checkpoint_dir=self.work_dir / "checkpoints",
        )

        # 3. Cross-layer IPC bus + isolated FastLoopRuntime
        self.ipc: IPCBus = (
            ZmqIPCBus() if cfg.orchestrator.ipc_backend == "zmq_shm" else InProcessIPCBus()
        )
        self.fast_loop = FastLoopRuntime(
            cfg=cfg,
            robot=self.robot,
            ipc_bus=self.ipc,
            twm=self.twm,
            ppo=self.ppo,
            episode_buffer=self.episode_buffer,
            explore_ppo=explore_ppo,
        )

        # 4. Frozen Qwen-3.8-Max-0902 client (or offline fallback)
        if vlm_client is not None:
            self.vlm_client = vlm_client
        elif use_live_vlm:
            self.vlm_client = QwenMultimodalClient(
                api_key=cfg.api_key(),
                model=cfg.vlm_model(),
                base_url=cfg.vlm_base_url(),
            )
        else:
            self.vlm_client = DeterministicFallbackVLM()

        # 5. Strictly typed tools
        self.calib_tool = AutoCalibTool(
            robot=self.robot,
            residual_threshold_mm=cfg.orchestrator.auto_calib_residual_mm,
            target_mm=cfg.orchestrator.auto_calib_target_mm,
            confirm_frames=cfg.orchestrator.auto_calib_confirm_frames,
        )
        self.perceive_tool = PerceiveTool(
            robot=self.robot,
            vlm_client=self.vlm_client,
            use_vlm=use_live_vlm or (vlm_client is not None),
            use_sift_refinement=cfg.perception.use_sift_refinement,
            sift_min_inliers=cfg.perception.sift_min_inliers,
        )
        self.skill_lib = AtomicSkillLibrary(default_tilted_deg=cfg.skills.default_tilted_deg)
        self.skill_planner = SkillPlanner(
            vlm_client=self.vlm_client,
            use_llm=use_live_vlm or (vlm_client is not None),
            default_tilted_deg=cfg.skills.default_tilted_deg,
            naive_initial_skill=naive_initial_skill,
            skill_lib=self.skill_lib,
        )
        self.verifier = EffectVerifier(cfg.verify)
        self.decomposer = TaskDecomposer(
            vlm_client=self.vlm_client, use_llm=use_live_vlm or (vlm_client is not None)
        )
        self.orl_tool = OnlineORLTool(self.episode_buffer, self.trainer, self.fast_loop)

        # 6. Slow-loop StateGraph + JSONL audit logger (traces committed strictly after VerifyEffect!)
        self.nodes = TVWLAGraphNodes(
            cfg=cfg,
            robot=self.robot,
            ipc_bus=self.ipc,
            calib_tool=self.calib_tool,
            perceive_tool=self.perceive_tool,
            skill_lib=self.skill_lib,
            skill_planner=self.skill_planner,
            orl_tool=self.orl_tool,
            episode_buffer=self.episode_buffer,
            verifier=self.verifier,
            decomposer=self.decomposer,
            trace_committer=self.fast_loop.commit_pending_trace,
        )
        self.graph = build_tvwla_state_graph(self.nodes, cfg)
        self.audit = AuditLogger(log_path=self.work_dir / "orchestration_audit.jsonl")

        # 7. Competition compliance guard (freezes weights/tools/prompts/URDF/config in competition mode)
        self._prompts = collect_runtime_prompts()
        self.compliance = CompetitionComplianceGuard(cfg.run_mode)
        self.fingerprint = self.compliance.freeze(self.twm, self.ppo, self.skill_lib, self.cfg, self._prompts)

    @classmethod
    def from_yaml(cls, config_path: str | Path, **kwargs) -> "TVWLAHarnessApp":
        return cls(load_config(config_path), **kwargs)

    @property
    def total_trainable_params(self) -> int:
        return self.twm.num_trainable_params() + self.ppo.num_trainable_params()

    def start(self) -> "TVWLAHarnessApp":
        self.fast_loop.start_background()
        return self

    def close(self) -> None:
        self.fast_loop.stop_background()
        self.ipc.close()

    def __enter__(self) -> "TVWLAHarnessApp":
        return self.start()

    def __exit__(self, *args) -> None:
        self.close()

    async def run_task(
        self,
        task_prompt: str,
        task_id: Optional[str] = None,
        place_target: Optional[List[float]] = None,
        sim_object: Optional[SimObject] = None,
        demo_summary: Optional[str] = None,
        demo_order: Optional[List[str]] = None,
        max_steps: int = 160,
    ) -> HarnessState:
        """Run a full slow-loop StateGraph episode from CalibCheck to terminal state."""
        if sim_object is not None:
            self.robot.reset(sim_object)
        else:
            self.robot.reset()

        init_state = HarnessState(
            task_id=task_id or f"task_{uuid.uuid4().hex[:8]}",
            task_prompt=task_prompt,
            max_retries=self.cfg.orchestrator.max_retries,
            orl_episodes_buffered=self.episode_buffer.pending_count,
            place_target=place_target,
            run_mode=self.cfg.run_mode,
            demo_summary=demo_summary,
        )
        if demo_order:
            init_state.memory.demo_order = list(demo_order)
        # A fresh EpisodeMemory per episode: never carried across episodes (mandatory in competition mode)
        final_state = await self.graph.run(init_state, max_steps=max_steps, audit_hook=self.audit.on_node)
        self.compliance.assert_integrity(self.twm, self.ppo, self.skill_lib, self.cfg, self._prompts)
        return final_state
