"""v6.5 TaskDecompose: instruction (+ optional in-episode official demo summary) -> ordered subgoals.

Frozen Qwen proposes the subgoal list from the instruction, the structured memory and (when the protocol
allows it, i.e. after the evaluation episode has started) a summary of the official demonstration.
Output is strictly validated against the skill vocabulary and memory object ids; otherwise a deterministic
rule fallback is used. Nothing task-specific is prepared ahead of time.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from tvwla.llm.protocol import VLMClientProtocol
from tvwla.schemas.memory import Subgoal
from tvwla.schemas.state import ALL_SKILL_NAMES, HarnessState

logger = logging.getLogger(__name__)

_DECOMPOSE_SYSTEM_PROMPT = (
    "You are the TaskDecompose agent of the TVWLA v6.5 manipulation harness. Split the instruction into an "
    "ordered list of atomic subgoals using ONLY the allowed skills and ONLY object ids present in memory. "
    "If a demonstration summary is given, follow the demonstrated order. Output strict JSON only."
)

# Skills whose typed parameter schemas strictly require a spatial 3D target (from object_id or destination)
_SPATIAL_TARGET_SKILLS = frozenset({"press", "push", "pull", "slide", "align", "insert", "pour", "support"})


class TaskDecomposer:
    def __init__(self, vlm_client: Optional[VLMClientProtocol] = None, use_llm: bool = False) -> None:
        self.vlm_client = vlm_client
        self.use_llm = use_llm and vlm_client is not None
        self.last_llm_used = False

    def decompose(self, state: HarnessState) -> List[Subgoal]:
        self.last_llm_used = False
        if self.use_llm and self.vlm_client is not None and state.memory.objects:
            sgs = self._query_qwen(state)
            if sgs:
                self.last_llm_used = True
                return sgs
        return self.rule_based(state)

    # ------------------------------------------------------------------ rule fallback
    @staticmethod
    def rule_based(state: HarnessState) -> List[Subgoal]:
        mem = state.memory
        ids = list(mem.objects)
        if not ids:
            return []
        # Imitation: when a demonstrated object order is known, process objects in that order
        if mem.demo_order:
            label_to_id = {e.label: oid for oid, e in mem.objects.items()}
            ordered = [label_to_id[l] for l in mem.demo_order if l in label_to_id]
            targets = ordered or [state.active_object_id or ids[0]]
        else:
            targets = [state.active_object_id or ids[0]]
        out: List[Subgoal] = []
        for k, oid in enumerate(targets):
            out.append(Subgoal(subgoal_id=f"sg{2 * k}_grasp_{oid}", description=f"grasp {oid}", skill_hint="grasp", target_object=oid))
            if state.place_target is not None:
                out.append(
                    Subgoal(
                        subgoal_id=f"sg{2 * k + 1}_place_{oid}",
                        description=f"place {oid}",
                        skill_hint="place",
                        target_object=oid,
                        destination=list(state.place_target),
                    )
                )
        return out

    # ------------------------------------------------------------------ Qwen
    def _query_qwen(self, state: HarnessState) -> List[Subgoal]:
        assert self.vlm_client is not None
        payload: Dict[str, Any] = {
            "instruction": state.task_prompt,
            "memory": state.memory.to_prompt_dict(),
            "default_place_target": state.place_target,
            "allowed_skills": sorted(ALL_SKILL_NAMES),
        }
        if state.demo_summary:
            payload["demonstration_summary"] = state.demo_summary
        prompt = (
            f"State JSON:\n{json.dumps(payload, ensure_ascii=False, default=float)}\n"
            'Return ONLY JSON: {"subgoals": [{"skill": "<allowed>", "object_id": "<memory id or null>", '
            '"destination": [x, y, z] or null, "arm": "left|right|auto", "weight": <float>}]}'
        )
        try:
            raw = self.vlm_client.infer_json(prompt=prompt, system_prompt=_DECOMPOSE_SYSTEM_PROMPT)
            items = raw.get("subgoals", []) if isinstance(raw, dict) else []
            out: List[Subgoal] = []
            for k, it in enumerate(items[:24]):
                skill = str(it.get("skill", ""))
                oid = it.get("object_id")
                if skill not in ALL_SKILL_NAMES:
                    raise ValueError(f"invalid skill '{skill}'")
                if oid is not None and oid not in state.memory.objects:
                    raise ValueError(f"unknown object id '{oid}'")
                dest = it.get("destination")
                if dest is not None and (not isinstance(dest, list) or len(dest) != 3):
                    raise ValueError("destination must be [x, y, z]")
                hint = "grasp" if skill.endswith("_grasp") else ("place" if skill == "place_controlled" else skill)
                if hint in _SPATIAL_TARGET_SKILLS and oid is None and dest is None:
                    raise ValueError(f"skill '{hint}' requires either a valid object_id or a 3D destination")
                arm = it.get("arm", "auto") if it.get("arm", "auto") in ("left", "right", "auto") else "auto"
                out.append(
                    Subgoal(
                        subgoal_id=f"sg{k}_{hint}_{oid or 'scene'}",
                        description=str(it.get("description", "")),
                        skill_hint=hint,
                        target_object=oid,
                        destination=[float(x) for x in dest] if dest else None,
                        arm=arm,
                        score_weight=float(it.get("weight", 1.0) or 1.0),
                    )
                )
            # Enforce explicit place_target: never silently drop required placement after grasping!
            if out and state.place_target is not None:
                has_place = any(sg.skill_hint in ("place", "insert", "release") for sg in out)
                if not has_place:
                    grasp_sgs = [sg for sg in out if sg.skill_hint in ("grasp", "regrasp")]
                    ref_oid = grasp_sgs[-1].target_object if grasp_sgs else (state.active_object_id or next(iter(state.memory.objects), None))
                    out.append(
                        Subgoal(
                            subgoal_id=f"sg{len(out)}_place_{ref_oid or 'scene'}",
                            description=f"place {ref_oid or 'object'} at target",
                            skill_hint="place",
                            target_object=ref_oid,
                            destination=[float(x) for x in state.place_target],
                        )
                    )
            return out
        except Exception as exc:
            logger.warning("Qwen TaskDecompose fallback triggered: %s", exc)
            return []
