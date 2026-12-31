"""Validated planning decisions, independent of model wire formats."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Subtask(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, str_strip_whitespace=True)

    subtask_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    instruction: str = Field(min_length=1, max_length=2000)
    completion_criteria: str = Field(min_length=1, max_length=1000)


class PlanDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, str_strip_whitespace=True)

    decision: Literal["start", "continue", "next", "revise", "finish", "blocked"]
    subtask: Subtask | None = None
    subtask_id: str | None = Field(default=None, min_length=1, max_length=64)
    evidence: str | None = Field(default=None, min_length=1, max_length=1500)
    plan: list[str] | None = Field(default=None, min_length=1, max_length=20)

    @model_validator(mode="after")
    def validate_payload(self):
        creates = self.decision in {"start", "next", "revise"}
        if creates != (self.subtask is not None):
            raise ValueError("Only start, next and revise require a complete subtask")
        if (self.decision == "continue") != (self.subtask_id is not None):
            raise ValueError("Only continue requires subtask_id")
        if self.decision in {"next", "revise", "finish", "blocked"} and not self.evidence:
            raise ValueError("next, revise, finish and blocked require observed evidence or a blocking reason")
        if self.plan is not None:
            if not creates or any(not item.strip() or len(item) > 500 for item in self.plan):
                raise ValueError("A short nonempty plan is only allowed with start, next or revise")
        return self


class DeferDecision(BaseModel):
    model_config = PlanDecision.model_config

    decision: Literal["defer"]
    subtask: Subtask
    evidence: str = Field(min_length=1, max_length=1500)
