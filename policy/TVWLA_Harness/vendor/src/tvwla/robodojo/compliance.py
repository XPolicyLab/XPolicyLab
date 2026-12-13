"""RoboDojo competition protocol compliance guard and frozen-system fingerprinting.

Enforces the dual-mode boundary (Section 5 of the v6.5 spec):

  Feature                              | research | competition
  -------------------------------------+----------+------------
  Mini-TWM inference                   |   yes    |    yes
  Residual PPO inference               |   yes    |    yes
  In-episode RSI reflection            |   yes    |    yes
  Dynamic task planning (incl. demo)   |   yes    |    yes
  Current-episode EpisodeMemory        |   yes    |    yes (cleared at episode end)
  Cross-episode experience buffering   |   yes    |    NO
  Online gradient updates              |   yes    |    NO
  Skill / prompt / config mutation     | ind. env |    NO
"""

from __future__ import annotations

import hashlib
import inspect
import json
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel

from tvwla.config import TVWLAConfig
from tvwla.schemas.state import LEGACY_SKILL_ALIASES
from tvwla.tactile.mini_twm import MiniTWM
from tvwla.tactile.residual_ppo import ResidualPPOPolicy
from tvwla.tools.atomic_skills import AtomicSkillLibrary


class ComplianceViolationError(RuntimeError):
    """Raised whenever an action violates the RoboDojo competition protocol."""


class SystemFingerprint(BaseModel):
    """Deterministic SHA-256 fingerprint of every frozen component."""

    weights_sha256: str
    skills_sha256: str
    prompts_sha256: str
    config_sha256: str
    combined_sha256: str


def collect_runtime_prompts(extra_prompts: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Collect the ACTUAL runtime system prompt text across perception, decomposition & planning."""
    from tvwla.orchestrator import skill_planner as sp_mod
    from tvwla.orchestrator import task_decomposer as td_mod
    from tvwla.tools import perceive as perc_mod

    prompts: Dict[str, str] = {
        "perceive_system_prompt": str(getattr(perc_mod, "_PERCEIVE_SYSTEM_PROMPT", "")),
        "decomposer_system_prompt": str(getattr(td_mod, "_DECOMPOSE_SYSTEM_PROMPT", "")),
        "planner_system_prompt": str(getattr(sp_mod, "_PLAN_SYSTEM_PROMPT", "")),
    }
    try:
        from tvwla.robodojo import perception as rd_perc_mod

        prompts["robodojo_rgb_system_prompt"] = str(getattr(rd_perc_mod, "_ROBODOJO_RGB_SYSTEM_PROMPT", ""))
        prompts["robodojo_wrist_system_prompt"] = str(getattr(rd_perc_mod, "_ROBODOJO_WRIST_SYSTEM_PROMPT", ""))
    except Exception:
        pass
    if extra_prompts:
        for k, v in extra_prompts.items():
            prompts[str(k)] = str(v)
    return prompts


def compute_system_fingerprint(
    twm: MiniTWM,
    ppo: ResidualPPOPolicy,
    skill_lib: AtomicSkillLibrary,
    cfg: TVWLAConfig,
    prompts: Optional[Dict[str, str]] = None,
) -> SystemFingerprint:
    h_w = hashlib.sha256()
    for net in (twm, ppo):
        for name, param in sorted(net.state_dict().items()):
            h_w.update(name.encode("utf-8"))
            h_w.update(param.detach().cpu().contiguous().numpy().tobytes())
    w_hex = h_w.hexdigest()

    # Hash skill metadata, full JSON schemas, aliases, default angles, AND actual implementation code!
    skill_spec: Dict[str, Any] = {
        "default_tilted_deg": float(skill_lib.default_tilted_deg),
        "aliases": {k: [v[0], v[1]] for k, v in sorted(LEGACY_SKILL_ALIASES.items())},
        "skills": {},
    }
    for name, sk in sorted(skill_lib.registry.items()):
        try:
            impl_src = inspect.getsource(type(sk))
        except (OSError, TypeError):
            impl_src = type(sk).__qualname__
        skill_spec["skills"][name] = {
            "category": sk.category,
            "schema": sk.param_model.model_json_schema(),
            "uses_ppo": sk.uses_ppo,
            "requires_holding": sk.requires_holding,
            "requires_bimanual": sk.requires_bimanual,
            "preparatory": sk.preparatory,
            "action_mask": [float(x) for x in sk.action_mask],
            "impl_sha256": hashlib.sha256(impl_src.encode("utf-8")).hexdigest(),
        }
    s_hex = hashlib.sha256(json.dumps(skill_spec, sort_keys=True).encode("utf-8")).hexdigest()

    # Hash ALL actual prompt texts (never just version tag labels)
    all_prompts = collect_runtime_prompts(prompts)
    p_hex = hashlib.sha256(json.dumps(all_prompts, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    # Hash config dump PLUS actual URDF file bytes so embodiment geometry cannot silently drift
    cfg_dump = cfg.model_dump(mode="json", exclude={"project_root"})
    urdf_path = cfg.resolve_urdf_path()
    urdf_hex = hashlib.sha256(urdf_path.read_bytes()).hexdigest() if urdf_path.is_file() else "missing"
    c_payload = {"config": cfg_dump, "urdf_sha256": urdf_hex}
    c_hex = hashlib.sha256(json.dumps(c_payload, sort_keys=True).encode("utf-8")).hexdigest()

    combined = hashlib.sha256(f"{w_hex}:{s_hex}:{p_hex}:{c_hex}".encode("utf-8")).hexdigest()
    return SystemFingerprint(
        weights_sha256=w_hex,
        skills_sha256=s_hex,
        prompts_sha256=p_hex,
        config_sha256=c_hex,
        combined_sha256=combined,
    )


class CompetitionComplianceGuard:
    """Enforces frozen-system invariants in RoboDojo competition mode."""

    def __init__(self, run_mode: Literal["research", "competition"] = "research") -> None:
        self.run_mode: Literal["research", "competition"] = run_mode
        self.frozen: bool = False
        self.baseline: Optional[SystemFingerprint] = None

    @property
    def is_competition(self) -> bool:
        return self.run_mode == "competition"

    def policy_matrix(self) -> Dict[str, bool]:
        comp = self.is_competition
        return {
            "mini_twm_inference": True,
            "ppo_residual_inference": True,
            "in_episode_rsi": True,
            "dynamic_task_planning": True,
            "current_episode_memory": True,
            "cross_episode_experience": not comp,
            "online_gradient_update": not comp,
            "eval_driven_skill_edit": not comp,
        }

    def freeze(
        self,
        twm: MiniTWM,
        ppo: ResidualPPOPolicy,
        skill_lib: AtomicSkillLibrary,
        cfg: TVWLAConfig,
        prompts: Optional[Dict[str, str]] = None,
    ) -> SystemFingerprint:
        """Freeze parameters and capture baseline fingerprint (mandatory before competition eval)."""
        if self.is_competition:
            twm.eval()
            ppo.eval()
            for net in (twm, ppo):
                for p in net.parameters():
                    p.requires_grad_(False)
            self.frozen = True
        self.baseline = compute_system_fingerprint(twm, ppo, skill_lib, cfg, prompts)
        return self.baseline

    def assert_integrity(
        self,
        twm: MiniTWM,
        ppo: ResidualPPOPolicy,
        skill_lib: AtomicSkillLibrary,
        cfg: TVWLAConfig,
        prompts: Optional[Dict[str, str]] = None,
    ) -> SystemFingerprint:
        """Verify that weights, skills, prompts, and config did not mutate during evaluation."""
        current = compute_system_fingerprint(twm, ppo, skill_lib, cfg, prompts)
        if self.is_competition and self.baseline is not None and current.combined_sha256 != self.baseline.combined_sha256:
            diffs = [
                k
                for k in ("weights_sha256", "skills_sha256", "prompts_sha256", "config_sha256")
                if getattr(current, k) != getattr(self.baseline, k)
            ]
            raise ComplianceViolationError(
                f"Frozen competition system mutated during evaluation! Changed components: {diffs}"
            )
        return current

    def assert_online_update_allowed(self) -> None:
        if self.is_competition:
            raise ComplianceViolationError(
                "Online gradient updates / cross-episode training are forbidden in RoboDojo competition mode."
            )

    def assert_cross_episode_memory_allowed(self) -> None:
        if self.is_competition:
            raise ComplianceViolationError(
                "Persisting memory or experience across evaluation episodes is forbidden in competition mode."
            )
