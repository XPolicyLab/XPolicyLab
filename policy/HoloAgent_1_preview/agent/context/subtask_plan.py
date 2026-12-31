"""Compact, image-grounded prompts for semantic planning without model tools."""

import json
from dataclasses import dataclass, replace
from itertools import groupby
from typing import Any, Literal, Mapping

from XPolicyLab.policy.HoloAgent_1_preview.agent.context.prompt import Prompt, PromptContext, _render, get_prompts_dir
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.subtask_plan.contracts import PlanDecision
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.toolkit import ImageAttachment, ToolOutput


@dataclass(frozen=True)
class PlanningMessage:
    role: Literal["user", "assistant"]
    text: str
    images: tuple[ImageAttachment, ...] = ()


@dataclass(frozen=True)
class PlanningTurn:
    observation: PlanningMessage
    decision: PlanDecision
    reply: str


def planning_history(turns: list[PlanningTurn], *, compact: bool) -> tuple[PlanningMessage, ...]:
    messages: list[PlanningMessage] = []
    for subtask_id, run in groupby(turns, key=lambda turn: turn.decision.subtask_id):
        group = list(run)
        if compact and subtask_id is not None and len(group) > 2:
            older, group = group[:-2], group[-2:]
            evidence = list(dict.fromkeys(turn.decision.evidence for turn in older if turn.decision.evidence))
            summary = {"historical_continue_windows": len(older), "subtask_id": subtask_id,
                       "model_reported_evidence": evidence}
            messages.extend((older[0].observation, PlanningMessage("assistant", json.dumps(summary, ensure_ascii=False))))
        for turn in group:
            messages.extend((turn.observation, PlanningMessage("assistant", turn.reply)))
    return tuple(messages)


def planning_observation_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Project observations for the planner without changing execution state."""
    return {key: value for key, value in metadata.items()
            if key in {"call_ok", "error", "remaining_steps", "execution", "assessment",
                       "image_cameras", "image_layout", "snapshot_id", "image_state_version", "captured_at"}}


def _select(metadata: Any, *keys: str) -> dict[str, Any]:
    return {key: metadata[key] for key in keys if key in metadata} if isinstance(metadata, dict) else {}


def planning_receipt_evidence(call_id: str, tool: str, data: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize acknowledged cell receipts without inferring visual outcomes."""
    evidence = {"call_id": call_id, "tool": tool,
                **_select(data, "call_ok", "error", "error_stage", "remaining_steps", "state_version")}
    feedback = data.get("feedback")
    motion = _select(feedback, "stop_reason", "no_execution", "pose_reached", "targets_reached",
                     "steps_executed", "executed_native_steps")
    if isinstance(feedback, dict):
        stop = _select(feedback.get("stop_evidence"), "reason", "arm", "waypoint", "required_waypoints")
        if stop:
            motion["stop_evidence"] = stop
        arms = feedback.get("arms")
        if isinstance(arms, dict):
            motion["arms"] = {name: _select(arm, "pose_reached", "opening_reached", "opening_status",
                                           "position_error_m", "orientation_error_rad")
                              for name, arm in arms.items()}
    if motion:
        evidence["feedback"] = motion
    execution = _select(data.get("execution"), "stop_reason", "no_execution", "execution_started",
                        "executed_actions", "acknowledged_commands", "chunks_executed")
    if execution:
        evidence["execution"] = execution
    assessment = _select(data.get("assessment"), "observed_state_version", "execution_status",
                         "execution_evidence", "stop_evidence")
    if assessment:
        evidence["assessment"] = assessment
    return evidence


def subtask_planning_prompt(task: str, *, for_cells: bool = False) -> Prompt:
    path = get_prompts_dir() / "runtime" / "subtask_plan.md"
    vocabulary = get_prompts_dir() / "runtime" / "subtask_actions.md"
    action_rule = "operation from the closed skill vocabulary below."
    arm_selection_rule = (
        "Before assigning an arm to pick up an unheld object, compare each available arm's\n"
        "reach at both the pickup and the intended release location. Prefer one arm that\n"
        "can plausibly grasp, carry and release without a handover, not simply the arm\n"
        "nearest the object. If both can grasp it, favor the clearer approach to the\n"
        "destination. Use current views and prior placement or reach feedback; image\n"
        "proximity alone does not establish reachability. Respect any required arm."
    )
    if for_cells:
        action_rule = (
            "operation. Prefer a skill from the vocabulary below when it fits. If no listed skill fits, "
            "decompose the task yourself and describe the next executable operation in your own words. "
            "Keep it grounded in current observations and the executor's available tools, with an observable "
            "completion criterion. Do not force a listed skill or report blockage merely because none fits."
        )
        arm_selection_rule = (
            "Choose arms based on the constraints of the entire operation, not just pickup reach.\n"
            "Use current observations and execution feedback to assess reach, clearance, stability,\n"
            "orientation, and alignment through grasp, transport, placement, and release as applicable.\n"
            "Use one arm when it can meet those constraints. Consider coordinated use of both arms\n"
            "from the outset when the operation requires maintaining orientation, settling onto\n"
            "multiple supports, or stabilizing a target while manipulating it. Choose cooperation\n"
            "when it better satisfies the constraints, and state each arm's role in the same subtask.\n"
            "Cooperating on the same operation is not a handover. Respect any required arm; image\n"
            "proximity alone does not establish reachability.\n"
            "If neither arm can safely carry the object from pickup to the final destination, or the\n"
            "arm already holding it cannot reach the destination, plan a transfer. Use an in-air handover\n"
            "only with shared reach, clearance, and a stable receiving grasp before the giver releases.\n"
            "If a handover is unsuitable, place the object on a clear, stable intermediate surface\n"
            "closer to the destination, reachable by the current arm for placement and by the receiving\n"
            "arm for pickup and onward placement. Verify the object is stable and released before\n"
            "assigning the receiving arm to pick it up. Treat the transfer or intermediate placement\n"
            "and final placement as separate subtasks; keep the final destination pending in plan."
        )
    system = _render(path, {"action_rule": action_rule, "arm_selection_rule": arm_selection_rule})
    if for_cells:
        system += (
            "\n\nUse window_receipts and the fresh scene to evaluate any checkpoint reason, which is the executor's "
            "report, not verified state. Assessment is reviewer-reported when present. Call validity, pose "
            "arrival, and actor action counts alone do not prove attachment or placement. Use the scene's "
            "remaining_steps when known; an earlier receipt's value is historical, not a current budget. "
            "Distinguish a rejected path, a partial action, and a cell error. If a strategy repeatedly fails "
            "without progress, revise to a materially different step or stop instead of repeating it."
        )
    return Prompt(system=system + "\n\n" + vocabulary.read_text(),
                  user="Overall task:\n" + task, sources=(str(path), str(vocabulary)))


def build_subtask_prompt(context: PromptContext) -> Prompt:
    prompt = subtask_planning_prompt(context.task)
    if context.episode is not None:
        prompt = prompt.append(system="Environment description:\n"
                               + context.episode.description.environment.model_dump_json())
        requirements = getattr(context.episode, "task_requirements", "")
        if requirements:
            prompt = prompt.append(user=requirements)
    return prompt


def planning_observation(base: Prompt, feedback: ToolOutput | None, *, include_task: bool) -> Prompt:
    if not include_task:
        base = replace(base, user="", images=())
    if feedback is None:
        return base
    metadata = planning_observation_metadata(feedback.to_dict(for_model=True))
    return replace(base, images=tuple(feedback.images)).append(
        user="Latest observed execution feedback (historical images describe earlier states):\n"
             + json.dumps(metadata, ensure_ascii=False, allow_nan=False))


def planning_checkpoint(base: Prompt, state: dict, feedback: ToolOutput | None, *,
                        include_task: bool = True) -> Prompt:
    if not include_task:
        base = replace(base, user="", images=())
    prompt = base.append(user="Planning state (completion evidence is model-reported, not an official verdict):\n"
                         + json.dumps(state, ensure_ascii=False, allow_nan=False))
    return planning_observation(prompt, feedback, include_task=True)
