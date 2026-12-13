"""SkillPlan decision node (v6.5): subgoal-driven, precondition-checked, parameter-level RSI.

Candidates are (skill x parameter variant). A failure blacklists the exact FailureRecord signature
(object x skill x params), not the whole skill, so a failed top grasp can be retried at another grasp point
or depth. Frozen Qwen may pick among validated candidates; its choice must pass the same preconditions.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tvwla.llm.protocol import VLMClientProtocol
from tvwla.schemas.memory import FailureRecord
from tvwla.schemas.state import GraspObjectState, HarnessState, SkillDecision
from tvwla.tools.atomic_skills import AtomicSkillLibrary, SkillContext

logger = logging.getLogger(__name__)

_PLAN_SYSTEM_PROMPT = (
    "You are the SkillPlan agent inside the TVWLA v6.5 embodied manipulation harness. "
    "You may ONLY choose ONE candidate from the provided candidate list (by index) and output strict JSON. "
    "Candidates already exclude failed (object, skill, parameter) combinations. Never output code or joint angles."
)

# Penalty added per previous failure of the same grasp mode on the same object (> rank gap -> switch mode first)
MODE_FAILURE_PENALTY = 2.5
VARIANT_PENALTY = 0.6


class SkillPlanner:
    """Combines subgoals, geometric priors, preconditions, RSI failure records and optional Qwen reasoning."""

    def __init__(
        self,
        vlm_client: Optional[VLMClientProtocol] = None,
        use_llm: bool = False,
        default_tilted_deg: float = 71.0,
        naive_initial_skill: Optional[str] = None,
        skill_lib: Optional[AtomicSkillLibrary] = None,
    ) -> None:
        self.vlm_client = vlm_client
        self.use_llm = use_llm and vlm_client is not None
        self.default_tilted_deg = float(default_tilted_deg)
        # Optional override for RSI benchmark ablations (e.g. start with top_grasp on mouse)
        self.naive_initial_skill = naive_initial_skill
        self.skill_lib = skill_lib or AtomicSkillLibrary(default_tilted_deg=default_tilted_deg)
        self.last_llm_used: bool = False
        self.last_candidates: List[Tuple[float, str, Dict[str, Any]]] = []
        self.last_rejections: List[str] = []

    # ------------------------------------------------------------------ entry
    def plan(self, state: HarnessState, ctx: Optional[SkillContext] = None) -> SkillDecision:
        if state.o_grasp is None:
            raise ValueError("SkillPlan requires state.o_grasp to be populated.")
        o = state.o_grasp
        ctx = ctx or SkillContext(p_cur=np.zeros(3), R_cur=np.eye(3), o_grasp=o, holding=state.picked_up)
        ctx.o_grasp = o
        ctx.holding = state.picked_up
        ctx.object_id = state.active_object_id
        self.last_rejections = []
        sg = state.active_subgoal()
        hint = sg.skill_hint if sg is not None else ("place" if (state.picked_up and state.place_target) else "grasp")

        # Holding + a destination -> placement (precondition-checked)
        if hint in ("place", "insert", "pour", "align", "release", "handover", "hold") or (state.picked_up and state.place_target is not None and hint == "grasp" and sg is None):
            if not state.picked_up:
                # Never place without holding: recover by (re)grasping the target first
                self.last_rejections.append(f"'{hint}' rejected: no object held -> grasp first")
            else:
                return self._plan_held_skill(state, ctx, hint, sg)

        if hint not in ("grasp", "regrasp", "place", "insert", "pour", "align", "release", "handover", "hold"):
            # Non-grasp subgoals (push/press/rotate/inspect ...) use the registry defaults + subgoal params
            decision = self._plan_generic(state, ctx, hint, sg)
            if decision is not None:
                return decision

        return self._plan_grasp(state, ctx)

    # ------------------------------------------------------------------ grasp family
    def _plan_grasp(self, state: HarnessState, ctx: SkillContext) -> SkillDecision:
        o = state.o_grasp
        assert o is not None
        if self.naive_initial_skill and not state.tried_skills and state.prep_steps == 0:
            name = self.naive_initial_skill
            return self._build_decision(name, o, "Initial baseline skill before RSI feedback.", obj_id=state.active_object_id, sg_id=state.active_subgoal_id)

        candidates = self._grasp_candidates(state, ctx)
        self.last_candidates = candidates
        if not candidates:
            prior = self._geometric_prior_order(o)
            return self._build_decision(prior[0], o, "All candidates exhausted; repeating geometric prior.", obj_id=state.active_object_id, sg_id=state.active_subgoal_id)

        self.last_llm_used = False
        if self.use_llm and self.vlm_client is not None:
            llm_decision = self._query_qwen_plan(state, ctx, candidates)
            if llm_decision is not None:
                self.last_llm_used = True
                return llm_decision

        score, name, params = candidates[0]
        failed_modes = sorted({a.skill_name for a in state.tried_skills})
        reason = f"Geometric prior for shape_id={o.shape_id} (score={score:.2f}, excluding failed signatures; failed={failed_modes})"
        return SkillDecision(skill_name=name, params=params, rationale=reason, object_id=state.active_object_id, subgoal_id=state.active_subgoal_id)

    def _grasp_candidates(self, state: HarnessState, ctx: SkillContext) -> List[Tuple[float, str, Dict[str, Any]]]:
        o = state.o_grasp
        assert o is not None
        active_oid = state.active_object_id
        # Scope RSI failures strictly to the active object so failures on object A never poison object B (P2-03)
        scoped_tried = [
            a for a in state.tried_skills
            if (active_oid is None) or (a.object_id is None) or (a.object_id == active_oid)
        ]
        failed_sigs = {a.params_signature for a in scoped_tried if a.params_signature}
        failed_sigs |= state.memory.failed_signatures(active_oid)
        failures_by_name: Dict[str, int] = {}
        for a in scoped_tried:
            failures_by_name[a.skill_name] = failures_by_name.get(a.skill_name, 0) + 1

        prior = self._geometric_prior_order(o)
        out: List[Tuple[float, str, Dict[str, Any]]] = []
        for rank, name in enumerate(prior):
            if self.skill_lib.is_preparatory(name):
                # Preparatory push never twice in a row (v6.0 looped push -> reperceive -> push until halt)
                if state.last_skill_was_prep or state.prep_steps >= 2:
                    continue
            base = self._build_decision(name, o, "").params
            skill, merged = self.skill_lib.resolve(name, base)
            pc = skill.preconditions(ctx, merged)
            if not pc.ok:
                self.last_rejections.append(f"{name}: {pc.reason}")
                continue
            variants = [base] + ([] if self.skill_lib.is_preparatory(name) else skill.variants(o, ctx, merged))
            for vi, params in enumerate(variants):
                params = {k: v for k, v in params.items() if k != "mode" or name == "grasp"}
                sig = FailureRecord.signature(name, params)
                if sig in failed_sigs:
                    continue
                score = rank + MODE_FAILURE_PENALTY * failures_by_name.get(name, 0) + VARIANT_PENALTY * vi
                if failures_by_name.get(name, 0) and vi == 0:
                    score += 0.25  # prefer a changed parameter set over an identical retry
                out.append((score, name, params))
        out.sort(key=lambda c: c[0])
        return out

    # ------------------------------------------------------------------ held-object skills
    def _plan_held_skill(self, state: HarnessState, ctx: SkillContext, hint: str, sg) -> SkillDecision:
        o = state.o_grasp
        assert o is not None
        dst = (sg.destination if sg is not None and sg.destination is not None else state.place_target) or None
        name = "place_controlled" if hint in ("place", "grasp") else hint
        params: Dict[str, Any] = {}
        if name == "place_controlled":
            params = {"p_dst": list(dst) if dst else [0.42, 0.14, max(o.p_obj[2], 0.03)], "yaw": o.yaw_rad(), "f_release": 0.1}
        elif name == "insert":
            params = {"p_hole": list(dst or o.p_obj), **(sg.params if sg else {})}
        elif name == "align":
            params = {"p_target": list(dst or o.p_obj), **(sg.params if sg else {})}
        elif name == "pour":
            params = {"p_container": list(dst or o.p_obj), **(sg.params if sg else {})}
        else:
            params = dict(sg.params) if sg else {}
        failed = state.memory.failed_signatures(state.active_object_id)
        skill, merged = self.skill_lib.resolve(name, params)
        if FailureRecord.signature(name, params) in failed:
            for v in skill.variants(o, ctx, merged):
                if FailureRecord.signature(name, v) not in failed:
                    params = v
                    break
        pc = self.skill_lib.check_preconditions(name, ctx, params)
        if not pc.ok and pc.suggest and pc.suggest != name:
            # e.g. insert misaligned -> align first
            self.last_rejections.append(f"{name}: {pc.reason} -> {pc.suggest}")
            if pc.suggest == "align":
                return SkillDecision(
                    skill_name="align",
                    params={"p_target": params.get("p_hole", list(o.p_obj))},
                    rationale=f"Precondition failed for {name}: {pc.reason}",
                    object_id=state.active_object_id,
                    subgoal_id=state.active_subgoal_id,
                )
        return SkillDecision(
            skill_name=name,
            params=params,
            rationale="Object held; executing destination skill." if pc.ok else f"Executing despite: {pc.reason}",
            object_id=state.active_object_id,
            subgoal_id=state.active_subgoal_id,
        )

    def _plan_generic(self, state: HarnessState, ctx: SkillContext, hint: str, sg) -> Optional[SkillDecision]:
        o = state.o_grasp
        try:
            skill = self.skill_lib.get(hint)
        except ValueError:
            return None
        params = skill.default_params(o, ctx) if hint not in ("grasp",) else {}
        if sg is not None:
            if sg.destination is not None:
                # Explicitly OVERRIDE default destination keys so user/subgoal targets are never masked by defaults!
                for key in ("p_end", "p_press", "p_target", "p_view", "p_support"):
                    if key in skill.param_model.model_fields:
                        params[key] = list(sg.destination)
                if skill.name == "push" and o is not None:
                    p_obj = np.asarray(o.p_obj, dtype=np.float64)
                    p_dst = np.asarray(sg.destination, dtype=np.float64)
                    d_xy = p_dst[:2] - p_obj[:2]
                    d_norm = float(np.linalg.norm(d_xy))
                    push_dir = (d_xy / d_norm) if d_norm > 1e-4 else np.array([1.0, 0.0])
                    z_push = max(float(p_obj[2]), 0.02)
                    params["p_start"] = [
                        float(p_obj[0] - 0.07 * push_dir[0]),
                        float(p_obj[1] - 0.07 * push_dir[1]),
                        z_push,
                    ]
                    params["p_end"] = [float(p_dst[0]), float(p_dst[1]), z_push]
                    params["preparatory"] = False
            params.update(sg.params)
        pc = skill.preconditions(ctx, params)
        if not pc.ok:
            self.last_rejections.append(f"{hint}: {pc.reason}")
            return None
        return SkillDecision(skill_name=hint, params=params, rationale=f"Subgoal '{hint}'", object_id=state.active_object_id, subgoal_id=state.active_subgoal_id)

    # ------------------------------------------------------------------ Qwen
    def _query_qwen_plan(
        self, state: HarnessState, ctx: SkillContext, candidates: List[Tuple[float, str, Dict[str, Any]]]
    ) -> Optional[SkillDecision]:
        assert state.o_grasp is not None and self.vlm_client is not None
        top = candidates[:6]
        payload = {
            "task_prompt": state.task_prompt,
            "active_object": state.active_object_id,
            "o_grasp": state.o_grasp.model_dump(),
            "memory": state.memory.to_prompt_dict(),
            "tried": [
                {"skill": a.skill_name, "failure": a.failure_type, "phase": a.phase, "sig": a.params_signature}
                for a in state.tried_skills
            ],
            "candidates": [
                {"index": i, "skill_name": n, "params": {k: v for k, v in p.items() if k in ("mode", "offset", "yaw", "tilt_deg", "pitch")}}
                for i, (_, n, p) in enumerate(top)
            ],
        }
        prompt = (
            "Choose the best next atomic skill candidate for this manipulation state.\n"
            f"State JSON:\n{json.dumps(payload, ensure_ascii=False, default=float)}\n"
            "Guidance:\n"
            "- shape_id=0 (sphere) / 2 (box): top grasp preferred\n"
            "- shape_id=1 (tall cylinder, h>0.13m): side grasp preferred\n"
            "- shape_id=3 (thin sheet/pouch): pinch grasp preferred\n"
            "- shape_id=4 (ergonomic mouse / irregular): tilted grasp preferred\n"
            "- after a failure prefer changing grasp point/depth or mode as indicated by the failure phase\n"
            'Return ONLY JSON: {"index": <int>, "rationale": "<short>"}'
        )
        try:
            raw = self.vlm_client.infer_json(prompt=prompt, system_prompt=_PLAN_SYSTEM_PROMPT)
            if "index" in raw:
                idx = int(raw["index"])
                if not (0 <= idx < len(top)):
                    logger.warning("Qwen returned out-of-range candidate index %s; using rule fallback.", idx)
                    return None
                _, name, params = top[idx]
            else:
                # Back-compat: legacy {"skill_name": ..., "params": ...} answers must match a candidate name
                name = str(raw.get("skill_name", ""))
                matches = [c for c in top if c[1] == name]
                if not matches:
                    logger.warning("Qwen selected non-candidate skill '%s'; enforcing fallback.", name)
                    return None
                _, name, params = matches[0]
            pc = self.skill_lib.check_preconditions(name, ctx, params)
            if not pc.ok:
                logger.warning("Qwen choice '%s' violates preconditions (%s); fallback.", name, pc.reason)
                return None
            return SkillDecision(
                skill_name=name,
                params=params,
                rationale=str(raw.get("rationale") or "Planned by frozen Qwen"),
                object_id=state.active_object_id,
                subgoal_id=state.active_subgoal_id,
            )
        except Exception as exc:
            logger.warning("Qwen SkillPlan fallback triggered: %s", exc)
            return None

    # ------------------------------------------------------------------ priors / params
    @staticmethod
    def _geometric_prior_order(o: GraspObjectState) -> List[str]:
        if o.shape_id == 4:
            return ["tilted_grasp", "push_align", "side_grasp", "pinch_grasp", "top_grasp"]
        if o.shape_id == 3:
            return ["pinch_grasp", "push_align", "tilted_grasp", "top_grasp"]
        if o.shape_id == 1 and o.dims[2] > 0.13:
            return ["side_grasp", "tilted_grasp", "top_grasp", "push_align"]
        if o.shape_id == 0:
            return ["top_grasp", "tilted_grasp", "pinch_grasp", "push_align"]
        return ["top_grasp", "tilted_grasp", "side_grasp", "push_align"]

    def _build_decision(
        self,
        skill_name: str,
        o: GraspObjectState,
        rationale: str,
        overrides: Optional[Dict[str, Any]] = None,
        obj_id: Optional[str] = None,
        sg_id: Optional[str] = None,
    ) -> SkillDecision:
        p_obj = list(o.p_obj)
        yaw = o.yaw_rad()
        width_norm = max(0.12, min(0.68, (o.dims[1] * 0.72) / 0.095))
        f_nom = float(max(0.35, min(0.68, 0.35 + 0.35 * o.weight_level + 0.15 * (1.0 - o.friction_prior))))

        params: Dict[str, Any]
        if skill_name == "top_grasp":
            params = {"p_obj": p_obj, "yaw": yaw, "grip_width": width_norm, "f_nom": f_nom}
        elif skill_name == "side_grasp":
            params = {"p_obj": p_obj, "yaw": yaw, "pitch": 0.85, "grip_width": width_norm, "f_nom": f_nom}
        elif skill_name == "tilted_grasp":
            params = {"p_obj": p_obj, "yaw": yaw, "tilt_deg": self.default_tilted_deg, "grip_width": width_norm, "f_nom": f_nom}
        elif skill_name == "pinch_grasp":
            params = {"p_obj": p_obj, "yaw": yaw, "grip_width": 0.14, "f_nom": max(f_nom, 0.48)}
        elif skill_name == "push_align":
            params = {
                "p_start": [p_obj[0] - 0.07, p_obj[1], max(p_obj[2], 0.02)],
                "p_end": [p_obj[0] + 0.03, p_obj[1], max(p_obj[2], 0.02)],
                "push_force": 0.32,
            }
        elif skill_name == "place_controlled":
            params = {"p_dst": [0.42, 0.14, max(p_obj[2], 0.03)], "yaw": yaw, "f_release": 0.1}
        else:
            skill = self.skill_lib.get(skill_name)
            ctx = SkillContext(p_cur=np.zeros(3), R_cur=np.eye(3), o_grasp=o)
            try:
                params = skill.default_params(o, ctx)
            except Exception:
                params = {}

        if overrides:
            for k in ("tilt_deg", "pitch", "grip_width", "f_nom", "push_force", "f_release"):
                if k in overrides and isinstance(overrides[k], (int, float)):
                    params[k] = float(overrides[k])

        return SkillDecision(skill_name=skill_name, params=params, rationale=rationale, object_id=obj_id, subgoal_id=sg_id)
