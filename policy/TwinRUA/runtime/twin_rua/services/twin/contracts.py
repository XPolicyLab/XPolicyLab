"""Public execution evidence consumed by the optional RGB twin."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from twin_rua.services.environment.contracts import ActionReply


@dataclass(frozen=True)
class ActionEvidence:
    request_id: str
    sequence: int
    execution_id: str | None
    execution_status: str
    state_version: int
    native_step: int

    @classmethod
    def from_reply(cls, reply: ActionReply) -> ActionEvidence:
        return cls(reply.identity.request_id, reply.identity.sequence,
                   reply.identity.execution_id, reply.execution_status,
                   reply.state_after.state_version, reply.state_after.native_steps)

    def to_dict(self) -> dict:
        return asdict(self)
