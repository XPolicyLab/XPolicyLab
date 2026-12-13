"""v6.5 structured episode memory: multi-object blackboard, subgoals, relations and RSI failure records.

Zero trainable parameters. Each object keeps the 16D O_grasp representation; the memory adds identity,
visibility / occlusion, positional uncertainty, holder hand, spatial relations and subgoal progress so the
slow loop can handle sequencing, imitation of observed orders, occlusion recall and partial-credit tasks.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

from tvwla.schemas.state_core import GraspObjectState

ObjectStatus = Literal["on_table", "held_left", "held_right", "held", "placed", "occluded", "unknown"]
SubgoalStatus = Literal["pending", "active", "done", "failed", "skipped"]
RelationType = Literal["on", "in", "stacked_on", "left_of", "right_of", "in_front_of", "behind", "near", "inside_zone"]


class ObjectMemory(BaseModel):
    """Per-object memory entry wrapping the 16D O_grasp physical vector."""

    object_id: str
    label: str = ""
    o_grasp: GraspObjectState
    status: ObjectStatus = "on_table"
    last_seen_step: int = 0
    last_seen_t: float = 0.0
    first_seen_step: int = 0
    pos_uncertainty_m: float = 0.005
    occluded: bool = False
    visible_count: int = 1
    source: str = "head"

    @property
    def position(self) -> np.ndarray:
        return np.asarray(self.o_grasp.p_obj, dtype=np.float64)

    def is_held(self) -> bool:
        return self.status in ("held_left", "held_right", "held")


class ObjectRelation(BaseModel):
    subject: str
    relation: RelationType
    target: str
    confidence: float = 1.0
    step: int = 0


class ObservationRecord(BaseModel):
    step: int
    t: float
    camera: str = "head"
    visible_ids: List[str] = Field(default_factory=list)
    note: str = ""


class Subgoal(BaseModel):
    """One ordered sub-objective of the current episode instruction."""

    subgoal_id: str
    description: str = ""
    skill_hint: str = "grasp"
    target_object: Optional[str] = None
    destination: Optional[List[float]] = None
    destination_label: Optional[str] = None
    arm: Literal["left", "right", "auto"] = "auto"
    status: SubgoalStatus = "pending"
    attempts: int = 0
    score_weight: float = 1.0
    params: Dict[str, Any] = Field(default_factory=dict)


# Perception-derived positions are excluded from failure signatures: the signature identifies HOW a skill was
# executed (mode, offsets, depth, jaw yaw...), so re-perceived object positions do not hide repeated strategies.
SIGNATURE_EXCLUDED_KEYS = ("p_obj", "p_start", "p_end")


class FailureRecord(BaseModel):
    """Fine-grained RSI failure key: object x phase x skill x parameters x reason."""

    object_id: Optional[str] = None
    phase: str = "unknown"
    skill_name: str
    params_signature: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)
    failure_type: str = "MISS_GRASP"
    reason: str = ""
    peak_surprise: float = 0.0
    step: int = 0

    @staticmethod
    def signature(skill_name: str, params: Dict[str, Any]) -> str:
        """Stable short hash of the geometric parameters that define *how* a skill was executed."""
        keyed: Dict[str, Any] = {}
        for k in sorted(params):
            if k in SIGNATURE_EXCLUDED_KEYS:
                continue
            v = params[k]
            if isinstance(v, (int, float)):
                keyed[k] = round(float(v), 3)
            elif isinstance(v, (list, tuple)) and all(isinstance(x, (int, float)) for x in v):
                keyed[k] = [round(float(x), 3) for x in v]
            elif isinstance(v, (str, bool)) or v is None:
                keyed[k] = v
        raw = json.dumps({"skill": skill_name, "p": keyed}, sort_keys=True)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


class EpisodeMemory(BaseModel):
    """Structured per-episode memory table (cleared at episode end in competition mode)."""

    objects: Dict[str, ObjectMemory] = Field(default_factory=dict)
    object_relations: List[ObjectRelation] = Field(default_factory=list)
    observation_history: List[ObservationRecord] = Field(default_factory=list)
    completed_subgoals: List[Subgoal] = Field(default_factory=list)
    pending_subgoals: List[Subgoal] = Field(default_factory=list)
    held_by_left: Optional[str] = None
    held_by_right: Optional[str] = None
    failed_attempts: List[FailureRecord] = Field(default_factory=list)
    initial_robot_pose: List[float] = Field(default_factory=list)
    demo_order: List[str] = Field(default_factory=list)
    step: int = 0
    # Uncertainty growth while an object is not observed (occluded / out of view)
    uncertainty_growth_m_per_step: float = 0.004
    max_uncertainty_m: float = 0.08
    association_radius_m: float = 0.06
    history_cap: int = 64

    # ------------------------------------------------------------------ observations
    def tick(self) -> int:
        self.step += 1
        return self.step

    def observe(
        self,
        detections: List[Tuple[str, GraspObjectState]],
        t: float = 0.0,
        camera: str = "head",
        full_view: bool = True,
    ) -> List[str]:
        """Fuse a set of (label, O_grasp) detections; returns the associated object ids.

        Uses one-to-one nearest-neighbour matching within a frame so multiple objects sharing the same
        label (e.g. four eggs) are NEVER merged into one identity. Objects not re-detected keep their
        last position and become `occluded` with linearly growing positional uncertainty.
        """
        step = self.tick()
        n_det = len(detections)
        assigned: List[Optional[str]] = [None] * n_det
        matched_oids: set[str] = set()
        prev_oids = {oid for oid, e in self.objects.items() if e.last_seen_step < step}

        # Pass 1: global one-to-one nearest-neighbour matching inside distance gate
        pairs: List[Tuple[float, int, str]] = []
        for idx, (label, og) in enumerate(detections):
            p = np.asarray(og.p_obj, dtype=np.float64)
            for oid, entry in self.objects.items():
                same_label = (not label) or (not entry.label) or entry.label == label
                if not same_label:
                    continue
                gate = self.association_radius_m + entry.pos_uncertainty_m + (0.15 if entry.is_held() else 0.0)
                d = float(np.linalg.norm(entry.position - p))
                if d < gate:
                    pairs.append((d, idx, oid))
        pairs.sort(key=lambda item: item[0])
        for _, idx, oid in pairs:
            if assigned[idx] is None and oid not in matched_oids:
                assigned[idx] = oid
                matched_oids.add(oid)

        # Pass 2: displaced unique previous-frame object fallback (e.g. single pushed object moved beyond gate).
        # Strictly requires: (a) object existed BEFORE this frame, (b) NOT already matched this frame,
        # (c) exactly ONE unmatched prior object AND ONE unmatched current detection share that label,
        # and (d) displacement is physically plausible (< 0.35 m).
        unmatched_by_label: Dict[str, List[int]] = {}
        for idx, (label, _) in enumerate(detections):
            if assigned[idx] is None and label:
                unmatched_by_label.setdefault(label, []).append(idx)
        for label, det_indices in unmatched_by_label.items():
            if len(det_indices) != 1:
                continue
            cand_oids = [
                oid for oid in prev_oids
                if oid not in matched_oids and self.objects[oid].label == label
            ]
            if len(cand_oids) == 1:
                idx = det_indices[0]
                oid = cand_oids[0]
                p = np.asarray(detections[idx][1].p_obj, dtype=np.float64)
                if float(np.linalg.norm(self.objects[oid].position - p)) < 0.35:
                    assigned[idx] = oid
                    matched_oids.add(oid)

        seen: List[str] = []
        for idx, (label, og) in enumerate(detections):
            oid = assigned[idx]
            if oid is None:
                oid = self._new_id(label)
                self.objects[oid] = ObjectMemory(
                    object_id=oid, label=label, o_grasp=og, last_seen_step=step, first_seen_step=step,
                    last_seen_t=t, pos_uncertainty_m=self._base_uncertainty(og), source=camera,
                )
            else:
                entry = self.objects[oid]
                entry.o_grasp = og
                entry.last_seen_step = step
                entry.last_seen_t = t
                entry.visible_count += 1
                entry.occluded = False
                entry.pos_uncertainty_m = self._base_uncertainty(og)
                entry.source = camera
                if entry.status in ("occluded", "unknown"):
                    entry.status = "on_table"
            seen.append(oid)

        if full_view:
            for oid, entry in self.objects.items():
                if oid in seen or entry.is_held():
                    continue
                entry.occluded = True
                if entry.status not in ("placed",):
                    entry.status = "occluded"
                age = step - entry.last_seen_step
                entry.pos_uncertainty_m = float(
                    min(self.max_uncertainty_m, self._base_uncertainty(entry.o_grasp) + age * self.uncertainty_growth_m_per_step)
                )
        self.observation_history.append(ObservationRecord(step=step, t=t, camera=camera, visible_ids=list(seen)))
        if len(self.observation_history) > self.history_cap:
            self.observation_history = self.observation_history[-self.history_cap :]
        self._refresh_relations()
        return seen

    @staticmethod
    def _base_uncertainty(og: GraspObjectState) -> float:
        return float(0.003 + 0.02 * (1.0 - og.confidence))

    def _new_id(self, label: str) -> str:
        base = "".join(ch if ch.isalnum() else "_" for ch in (label or "object").lower()).strip("_") or "object"
        idx = 0
        while f"{base}_{idx}" in self.objects:
            idx += 1
        return f"{base}_{idx}"

    def _associate(self, label: str, og: GraspObjectState, exclude_ids: Optional[set[str]] = None) -> Optional[str]:
        """Nearest-neighbour association gated by label agreement, position uncertainty, and frame exclusions."""
        p = np.asarray(og.p_obj, dtype=np.float64)
        excl = exclude_ids or set()
        best_id, best_d = None, math.inf
        for oid, entry in self.objects.items():
            if oid in excl:
                continue
            same_label = (not label) or (not entry.label) or entry.label == label
            gate = self.association_radius_m + entry.pos_uncertainty_m + (0.15 if entry.is_held() else 0.0)
            d = float(np.linalg.norm(entry.position - p))
            if same_label and d < gate and d < best_d:
                best_id, best_d = oid, d
        return best_id

    def _refresh_relations(self) -> None:
        rels: List[ObjectRelation] = []
        items = [(oid, e) for oid, e in self.objects.items() if not e.is_held()]
        for i, (a, ea) in enumerate(items):
            for b, eb in items[i + 1 :]:
                pa, pb = ea.position, eb.position
                dxy = float(np.linalg.norm(pa[:2] - pb[:2]))
                foot = 0.5 * max(eb.o_grasp.dims[0], eb.o_grasp.dims[1])
                if dxy < foot and pa[2] > pb[2] + 0.5 * eb.o_grasp.dims[2]:
                    rels.append(ObjectRelation(subject=a, relation="stacked_on", target=b, step=self.step))
                elif dxy < 0.5 * max(ea.o_grasp.dims[0], ea.o_grasp.dims[1]) and pb[2] > pa[2] + 0.5 * ea.o_grasp.dims[2]:
                    rels.append(ObjectRelation(subject=b, relation="stacked_on", target=a, step=self.step))
                elif dxy < 0.10:
                    rels.append(ObjectRelation(subject=a, relation="near", target=b, step=self.step))
                rel_lr = "left_of" if pa[1] > pb[1] else "right_of"
                rels.append(ObjectRelation(subject=a, relation=rel_lr, target=b, confidence=0.9, step=self.step))
        self.object_relations = rels

    # ------------------------------------------------------------------ holding
    def set_held(self, object_id: Optional[str], arm: str = "right") -> None:
        if object_id is None:
            return
        if arm == "left":
            self.held_by_left = object_id
            status: ObjectStatus = "held_left"
        elif arm == "right":
            self.held_by_right = object_id
            status = "held_right"
        else:
            self.held_by_right = object_id
            status = "held"
        if object_id in self.objects:
            self.objects[object_id].status = status
            self.objects[object_id].occluded = False

    def release(self, object_id: Optional[str], new_pos: Optional[List[float]] = None, placed: bool = True) -> None:
        if object_id is None:
            return
        if self.held_by_left == object_id:
            self.held_by_left = None
        if self.held_by_right == object_id:
            self.held_by_right = None
        entry = self.objects.get(object_id)
        if entry is not None:
            entry.status = "placed" if placed else "on_table"
            if new_pos is not None:
                entry.o_grasp = entry.o_grasp.model_copy(update={"p_obj": list(map(float, new_pos))})
            entry.last_seen_step = self.step

    def holder_of(self, object_id: Optional[str]) -> Optional[str]:
        if object_id is None:
            return None
        if self.held_by_left == object_id:
            return "left"
        if self.held_by_right == object_id:
            return "right"
        return None

    def anything_held(self) -> bool:
        return self.held_by_left is not None or self.held_by_right is not None

    # ------------------------------------------------------------------ subgoals
    def set_subgoals(self, subgoals: List[Subgoal]) -> None:
        self.pending_subgoals = list(subgoals)
        self.completed_subgoals = []

    def current_subgoal(self) -> Optional[Subgoal]:
        for sg in self.pending_subgoals:
            if sg.status in ("pending", "active"):
                return sg
        return None

    def activate_next(self) -> Optional[Subgoal]:
        sg = self.current_subgoal()
        if sg is not None:
            sg.status = "active"
        return sg

    def complete_subgoal(self, subgoal_id: str) -> None:
        for sg in self.pending_subgoals:
            if sg.subgoal_id == subgoal_id:
                sg.status = "done"
                self.completed_subgoals.append(sg.model_copy())
        self.pending_subgoals = [sg for sg in self.pending_subgoals if sg.status != "done"]

    def fail_subgoal(self, subgoal_id: str) -> None:
        for sg in self.pending_subgoals:
            if sg.subgoal_id == subgoal_id:
                sg.status = "failed"

    def all_subgoals_done(self) -> bool:
        return not any(sg.status in ("pending", "active") for sg in self.pending_subgoals)

    def progress(self) -> float:
        """Weighted partial-completion ratio in [0, 1] (aligns with stair-step task scoring)."""
        done_w = sum(sg.score_weight for sg in self.completed_subgoals)
        total_w = done_w + sum(sg.score_weight for sg in self.pending_subgoals if sg.status != "skipped")
        return float(done_w / total_w) if total_w > 1e-9 else 0.0

    # ------------------------------------------------------------------ failures
    def record_failure(self, rec: FailureRecord) -> None:
        rec.step = self.step
        self.failed_attempts.append(rec)

    def failures_for(self, object_id: Optional[str], skill_name: Optional[str] = None) -> List[FailureRecord]:
        return [
            f for f in self.failed_attempts
            if (object_id is None or f.object_id == object_id) and (skill_name is None or f.skill_name == skill_name)
        ]

    def failed_signatures(self, object_id: Optional[str]) -> set[str]:
        return {f.params_signature for f in self.failures_for(object_id)}

    # ------------------------------------------------------------------ export
    def to_prompt_dict(self, max_objects: int = 12) -> Dict[str, Any]:
        """Compact JSON-safe summary for the frozen Qwen planner."""
        objs = []
        for oid, e in list(self.objects.items())[:max_objects]:
            objs.append(
                {
                    "id": oid,
                    "label": e.label,
                    "p_obj": [round(x, 3) for x in e.o_grasp.p_obj],
                    "dims": [round(x, 3) for x in e.o_grasp.dims],
                    "shape_id": e.o_grasp.shape_id,
                    "status": e.status,
                    "occluded": e.occluded,
                    "pos_uncertainty_m": round(e.pos_uncertainty_m, 3),
                    "last_seen_step": e.last_seen_step,
                }
            )
        return {
            "step": self.step,
            "objects": objs,
            "relations": [r.model_dump() for r in self.object_relations if r.relation not in ("left_of", "right_of")][:16],
            "held_by_left": self.held_by_left,
            "held_by_right": self.held_by_right,
            "completed_subgoals": [sg.subgoal_id for sg in self.completed_subgoals],
            "pending_subgoals": [
                {"id": sg.subgoal_id, "skill": sg.skill_hint, "object": sg.target_object, "status": sg.status}
                for sg in self.pending_subgoals
            ],
            "recent_failures": [
                {"object": f.object_id, "phase": f.phase, "skill": f.skill_name, "type": f.failure_type, "sig": f.params_signature}
                for f in self.failed_attempts[-6:]
            ],
            "progress": round(self.progress(), 3),
            "demo_order": list(self.demo_order),
        }

    def reset(self) -> None:
        """Hard reset (end of episode). Competition mode forbids carrying memory across episodes."""
        fresh = EpisodeMemory(
            uncertainty_growth_m_per_step=self.uncertainty_growth_m_per_step,
            max_uncertainty_m=self.max_uncertainty_m,
            association_radius_m=self.association_radius_m,
            history_cap=self.history_cap,
        )
        for name in type(self).model_fields:
            setattr(self, name, getattr(fresh, name))
