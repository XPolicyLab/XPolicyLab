"""Declarative tools backed by an ``ObservationHub``."""

from __future__ import annotations

from twin_rua.observation.hub import ObservationHub
from twin_rua.tools.toolkit import (ToolDef, ToolOutput, ToolProvider, ToolSpec, bind_tools, schema)


def tool_specs() -> list[ToolSpec]:
    page = {"after_seq": {"type": "integer", "default": 0}, "limit": {"type": "integer", "default": 20}}
    text = {"type": "string"}
    strings = {"type": "array", "items": text}
    return [
        ToolSpec("capture_observation",
            "Read and persist a consistent published environment observation, including during motion.",
            schema({}), readonly=True),
        ToolSpec("get_latest_observation",
            "Read the latest shared observation and its freshness and world version.",
            schema({}), readonly=True),
        ToolSpec("get_observation",
            "Read a historical environment observation by observation ID.",
            schema({"observation_id": {"type": "string"}}, required=("observation_id",)), readonly=True),
        ToolSpec("list_observations",
            "List environment observations after a given sequence number.",
            schema(page), readonly=True),
        ToolSpec("publish_insight",
            "Publish a structured insight linked to an observation and world version.",
            schema(dict(observer_id=text, observation_id=text, world_version={"type": "integer"},
                        facts=strings, changes=strings, risks=strings,
                        confidence={"type": "number", "minimum": 0, "maximum": 1}, summary=text),
                   required=("observer_id", "observation_id", "world_version", "facts"))),
        ToolSpec("get_latest_insight", "Read the latest insight published by an observer.",
            schema({"observer_id": text}, required=("observer_id",)), readonly=True),
        ToolSpec("read_insight_updates", "Read new observer insights after a cursor.",
            schema({"observer_id": text, **page}, required=("observer_id",)), readonly=True),
    ]


class ObservationTools(ToolProvider):
    """Expose lightweight observation and insight operations as agent tools."""

    provider_id = "observation"

    def __init__(self, hub: ObservationHub | None) -> None:
        self._hub = hub

    def get_tools(self) -> list[ToolDef]:
        specs = tool_specs()
        return bind_tools(specs, provider_id=self.provider_id, invoke=self._invoke,
                          handlers={s.name: getattr(self, s.name) for s in specs})

    def _invoke(self, handler, **arguments):
        if self._hub is None:
            return ToolOutput(success=False, error="Observation profile is disabled",
                              extra={"no_execution": True})
        return handler(**arguments)

    def capture_observation(self) -> ToolOutput:
        return ToolOutput(extra=self._hub.capture_observation())

    def get_latest_observation(self) -> ToolOutput:
        return ToolOutput(extra=self._hub.latest_observation())

    def get_observation(self, observation_id: str) -> ToolOutput:
        try:
            return ToolOutput(extra=self._hub.get_observation(observation_id))
        except KeyError as exc:
            return ToolOutput(success=False, error=str(exc))

    def list_observations(self, after_seq: int = 0, limit: int = 20) -> ToolOutput:
        return ToolOutput(extra={"observations": self._hub.list_observations(after_seq=after_seq, limit=limit)})

    def publish_insight(
        self, observer_id: str, observation_id: str, world_version: int, facts: list[str],
        changes: list[str] | tuple[str, ...] = (), risks: list[str] | tuple[str, ...] = (),
        confidence: float | None = None, summary: str | None = None,
    ) -> ToolOutput:
        try:
            insight = self._hub.publish_insight(observer_id=observer_id, observation_id=observation_id,
                world_version=world_version, facts=facts, changes=changes, risks=risks, confidence=confidence, summary=summary)
            return ToolOutput(extra={"insight": insight})
        except (TypeError, ValueError) as exc:
            return ToolOutput(success=False, error=str(exc))

    def get_latest_insight(self, observer_id: str) -> ToolOutput:
        return ToolOutput(extra={"insight": self._hub.latest_insight(observer_id)})

    def read_insight_updates(self, observer_id: str, after_seq: int = 0, limit: int = 20) -> ToolOutput:
        insights = self._hub.read_insight_updates(observer_id, after_seq=after_seq, limit=limit)
        next_cursor = insights[-1]["insight_seq"] if insights else after_seq
        return ToolOutput(extra={"insights": insights, "next_cursor": next_cursor})


def build_observation_tools(hub: ObservationHub) -> list[ToolDef]:
    """Build observation tools in their stable public order."""
    return ObservationTools(hub).get_tools()
