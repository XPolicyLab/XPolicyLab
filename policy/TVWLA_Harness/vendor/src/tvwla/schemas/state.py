"""Global shared blackboard schemas (HarnessState, 16D GraspObjectState, skill decisions).

v6.5: the single-object blackboard is extended with a structured multi-object `EpisodeMemory`; the legacy
fields (`o_grasp`, `picked_up`, `place_target`, `tried_skills`) remain as views of the ACTIVE object so
older callers (scripts, RoboUSE bridge) keep working.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from tvwla.schemas.memory import EpisodeMemory, FailureRecord, ObjectMemory, Subgoal
from tvwla.schemas.state_core import GraspObjectState

# Canonical parameterized skill vocabulary (v6.5) and legacy v6.0 aliases (kept for compatibility)
CANONICAL_SKILLS: tuple[str, ...] = (
    "grasp", "place", "release",
    "push", "pull", "slide",
    "align", "insert", "rotate", "press",
    "tilt", "pour",
    "hold", "handover", "support",
    "inspect", "reobserve",
    "regrasp", "retract", "return_home",
)
LEGACY_SKILL_ALIASES: Dict[str, tuple[str, Dict[str, Any]]] = {
    "top_grasp": ("grasp", {"mode": "top"}),
    "side_grasp": ("grasp", {"mode": "side"}),
    "tilted_grasp": ("grasp", {"mode": "tilted"}),
    "pinch_grasp": ("grasp", {"mode": "pinch"}),
    "push_align": ("push", {"preparatory": True}),
    "place_controlled": ("place", {}),
}
ALL_SKILL_NAMES: frozenset[str] = frozenset(CANONICAL_SKILLS) | frozenset(LEGACY_SKILL_ALIASES)

FailureTypeLiteral = Literal[
    "MISS_GRASP",
    "SLIP_DROP",
    "TIMEOUT",
    "COLLISION",
    "IK_INFEASIBLE",
    "CONTACT_ANOMALY",
    "VERIFY_FAILED",
    "PLACE_MISS",
    "PRECONDITION",
    "UNCERTAIN",
]


class FailedAttempt(BaseModel):
    """Short-term RSI failure record (v6.5: object x phase x skill x params x reason)."""

    skill_name: str
    params: Dict[str, Any] = Field(default_factory=dict)
    failure_type: FailureTypeLiteral
    peak_surprise: float = 0.0
    message: str = ""
    object_id: Optional[str] = None
    phase: str = "unknown"
    params_signature: str = ""


class SkillDecision(BaseModel):
    """Strict schema returned by SkillPlan agent/policy (validated against the skill registry vocabulary)."""

    skill_name: str
    params: Dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    object_id: Optional[str] = None
    subgoal_id: Optional[str] = None
    arm: Literal["left", "right", "auto"] = "auto"

    @field_validator("skill_name")
    @classmethod
    def _known_skill(cls, v: str) -> str:
        if v not in ALL_SKILL_NAMES:
            raise ValueError(f"Unknown skill '{v}'. Allowed: {sorted(ALL_SKILL_NAMES)}")
        return v


class VerifyRecord(BaseModel):
    """Outcome of one VerifyEffect check."""

    skill_name: str
    outcome: Literal["SUCCESS", "PARTIAL", "UNCERTAIN", "FAILURE"]
    reason: str = ""
    object_id: Optional[str] = None
    evidence: Dict[str, Any] = Field(default_factory=dict)


class HarnessState(BaseModel):
    """Global blackboard flowing through the StateGraph lifecycle."""

    task_id: str
    task_prompt: str
    calib_residual_mm: float = 0.0
    calib_ok: bool = False
    calib_attempts: int = 0
    o_grasp: Optional[GraspObjectState] = None
    active_skill: Optional[Dict[str, Any]] = None
    execution_status: Literal["IDLE", "RUNNING", "SUCCESS", "SOFT_FAIL", "HARD_STOP"] = "IDLE"
    failure_reason: Optional[str] = None
    last_failure_type: Optional[str] = None
    last_peak_surprise: float = 0.0
    last_event_trace_path: Optional[str] = None
    last_event_metrics: Dict[str, Any] = Field(default_factory=dict)
    tried_skills: List[FailedAttempt] = Field(default_factory=list)
    retry_count: int = 0
    max_retries: int = 3
    prep_steps: int = 0
    orl_episodes_buffered: int = 0
    orl_updates_completed: int = 0
    place_target: Optional[List[float]] = None
    picked_up: bool = False
    node_history: List[str] = Field(default_factory=list)

    # ---- v6.5 multi-object memory + verification state
    run_mode: Literal["research", "competition"] = "research"
    memory: EpisodeMemory = Field(default_factory=EpisodeMemory)
    active_object_id: Optional[str] = None
    active_subgoal_id: Optional[str] = None
    last_verify: Optional[VerifyRecord] = None
    verify_history: List[VerifyRecord] = Field(default_factory=list)
    reobserve_count: int = 0
    local_fix_count: int = 0
    local_route: Literal["execute", "replan"] = "replan"
    last_skill_was_prep: bool = False
    pre_action_obj_pos: Optional[List[float]] = None
    task_complete: bool = False
    demo_summary: Optional[str] = None

    def active_object(self) -> Optional[ObjectMemory]:
        if self.active_object_id is None:
            return None
        return self.memory.objects.get(self.active_object_id)

    def active_subgoal(self) -> Optional[Subgoal]:
        for sg in self.memory.pending_subgoals:
            if sg.subgoal_id == self.active_subgoal_id:
                return sg
        return None

    def sync_legacy_views(self) -> None:
        """Keep v6.0 single-object fields consistent with the active object in memory."""
        obj = self.active_object()
        if obj is not None:
            self.o_grasp = obj.o_grasp
            self.picked_up = obj.is_held()


__all__ = [
    "ALL_SKILL_NAMES",
    "CANONICAL_SKILLS",
    "EpisodeMemory",
    "FailedAttempt",
    "FailureRecord",
    "GraspObjectState",
    "HarnessState",
    "LEGACY_SKILL_ALIASES",
    "ObjectMemory",
    "SkillDecision",
    "Subgoal",
    "VerifyRecord",
]
