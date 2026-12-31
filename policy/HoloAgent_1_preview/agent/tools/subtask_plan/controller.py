"""Bounded subtask execution through the existing executor and receipt lifecycle."""

from collections.abc import Callable

from XPolicyLab.policy.HoloAgent_1_preview.agent.artifacts.annotations import snapshot_preview_labels
from XPolicyLab.policy.HoloAgent_1_preview.agent.execution import ToolExecutor
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.toolkit import ToolOutput

from .contracts import DeferDecision, PlanDecision, Subtask


class PlanningStopped(RuntimeError):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


class SubtaskState:
    def __init__(self, max_checks: int):
        self.max_checks = max_checks
        self.current: Subtask | None = None
        self.plan: list[str] = []
        self.completed: list[dict] = []
        self.used_ids: set[str] = set()
        self.checks = 0
        self.finished = False

    @property
    def window_exhausted(self) -> bool:
        return self.current is not None and self.checks >= self.max_checks

    def context(self) -> dict:
        return {
            "plan": self.plan,
            "current_subtask": self.current.model_dump() if self.current else None,
            "completed_subtasks": self.completed,
            "execution_windows_used": self.checks,
            "execution_windows_limit": self.max_checks,
        }

    def advance(self, decision: PlanDecision) -> None:
        if self.finished:
            raise ValueError("The plan has already finished")
        kind = decision.decision
        if kind == "blocked":
            raise PlanningStopped("blocked", decision.evidence)
        if kind == "finish":
            return
        if kind == "start":
            if self.current is not None:
                raise ValueError("start is only valid before the first subtask")
        elif self.current is None:
            raise ValueError(f"{kind} requires a current subtask")
        if kind == "continue":
            if decision.subtask_id != self.current.subtask_id:
                raise ValueError("continue must reference the current subtask_id")
        elif kind == "revise":
            if decision.subtask.subtask_id != self.current.subtask_id:
                raise ValueError("revise must preserve the current subtask_id and execution budget")
        elif decision.subtask.subtask_id in self.used_ids:
            raise ValueError("A new subtask requires a previously unused subtask_id")
        if kind in {"start", "next"}:
            if self.current is not None:
                self.completed.append({"subtask_id": self.current.subtask_id,
                                       "instruction": self.current.instruction,
                                       "completion_evidence": decision.evidence})
            self.used_ids.add(decision.subtask.subtask_id)
            self.checks = 0
        if decision.subtask is not None:
            self.current = decision.subtask
        if decision.plan is not None:
            self.plan = decision.plan
        if self.checks >= self.max_checks:
            raise PlanningStopped("subtask_check_limit", "Subtask execution window budget exhausted")
        self.checks += 1


class PlanReviewRequired(ValueError):
    """The planner must choose a different decision before execution resumes."""


class DeferrableSubtaskState(SubtaskState):
    def __init__(self, max_checks: int):
        super().__init__(max_checks)
        self.deferred: list[tuple[Subtask, str]] = []

    def context(self) -> dict:
        return {
            **super().context(),
            "execution_window_exhausted": self.window_exhausted,
            "deferred_subtasks": [dict(subtask.model_dump(), deferral_evidence=evidence)
                                  for subtask, evidence in self.deferred],
        }

    def advance(self, decision: PlanDecision | DeferDecision) -> None:
        if self.window_exhausted:
            if decision.decision in {"start", "continue", "revise"}:
                raise PlanReviewRequired("The current goal is out of windows. Use defer, next, finish or blocked.")
            if decision.subtask is not None and (
                decision.subtask.subtask_id in self.used_ids
                or self._goal_text(decision.subtask) == self._goal_text(self.current)
            ):
                raise PlanReviewRequired("A replacement requires a new ID and a genuinely independent goal.")
        if decision.subtask is not None and any(
            self._goal_text(decision.subtask) == self._goal_text(subtask)
            or decision.subtask.subtask_id == subtask.subtask_id
            for subtask, _ in self.deferred
        ):
            raise PlanReviewRequired("A deferred goal cannot be attempted again in this episode.")
        if not isinstance(decision, DeferDecision):
            super().advance(decision)
            return
        if self.finished or not self.window_exhausted or self.current is None:
            raise PlanReviewRequired("defer is only valid for a current goal that is out of windows.")
        self.deferred.append((self.current, decision.evidence))
        self.current = decision.subtask
        self.used_ids.add(decision.subtask.subtask_id)
        self.checks = 1

    @staticmethod
    def _goal_text(subtask: Subtask) -> tuple[str, str]:
        return (" ".join(subtask.instruction.casefold().split()),
                " ".join(subtask.completion_criteria.casefold().split()))


class SubtaskController(SubtaskState):
    def __init__(self, executor: ToolExecutor, *, max_checks: int, check_active: Callable[[], None]):
        super().__init__(max_checks)
        self.executor = executor
        self.check_active = check_active
        self.calls = 0
        schemas = {item["name"]: item for item in executor.get_tool_schemas()}
        if not {"actor_act", "finish"}.issubset(schemas):
            raise ValueError("subtask_plan requires internal actor_act and finish capabilities")
        properties = schemas["actor_act"]["input_schema"]["properties"]
        self.active_groups = properties["active_groups"]["items"]["enum"]
        self.max_chunks = properties["max_chunks"]["default"]
        self.actions_per_chunk = properties["actions_per_chunk"]["default"]

    def apply(self, decision: PlanDecision) -> ToolOutput | None:
        self.check_active()
        self.advance(decision)
        if decision.decision == "finish":
            output = self._call("finish", {"status": "success", "summary": decision.evidence})
            if not output.success or output.error or not output.extra.get("submitted"):
                raise PlanningStopped("finish_failed", output.error or "No finish submission receipt")
            self.finished = True
            return output
        output = self._call("actor_act", {
            "instruction": self.current.instruction,
            "active_groups": list(self.active_groups),
            "actions_per_chunk": self.actions_per_chunk,
            "max_chunks": self.max_chunks,
        })
        if output.extra.get("execution", {}).get("execution_uncertain"):
            raise PlanningStopped("execution_uncertain", "Physical acknowledgement is uncertain; do not replay")
        if not output.success or output.error:
            raise PlanningStopped("actor_error", output.error or "Actor execution failed; no automatic retry")
        if not output.images:
            raise PlanningStopped("observation_unavailable", "Actor feedback has no current image for planning")
        state_version = output.extra.get("state", {}).get("state_version")
        if state_version is None or output.extra.get("image_state_version") != state_version:
            raise PlanningStopped("observation_unavailable", "Actor image does not match acknowledged state")
        return output

    def _call(self, name: str, arguments: dict) -> ToolOutput:
        labels = self.current.model_dump() if self.current is not None else {}
        with snapshot_preview_labels(labels):
            return self._execute(name, arguments)

    def _execute(self, name: str, arguments: dict) -> ToolOutput:
        self.check_active()
        self.calls += 1
        receipt = self.executor.submit(name, arguments)
        while receipt.output is None:
            if not receipt.job_id:
                raise PlanningStopped("execution_error", "Execution returned neither output nor a job identity")
            try:
                self.check_active()
            except BaseException:
                self.executor.cancel_job(receipt.job_id)
                raise
            receipt = self.executor.job_result(receipt.job_id, timeout=0.1)
        return receipt.output
