"""Explicit source-to-embodiment routing for optional ActionDiT projections.

Provenance:
    Internal source: archived NOE extraction (F055).
    Source SHA256: 8999cc51704c7250aa42c1d1dba449a4100d015fcf26320aae25b0149a8ed61c.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F055 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from dataclasses import dataclass, field
from typing import Iterable


@dataclass(frozen=True)
class ActionProjection:
    """Retain the source ``ActionProjection`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::ActionProjection; see module provenance (F055).
    """

    enabled: bool = False
    profiles: tuple[str, ...] = ()
    source_profiles: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_config(cls, value: dict | None) -> "ActionProjection":
        """Retain the source ``ActionProjection.from_config`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ActionProjection.from_config; see module provenance
            (F055).
        """
        if value is None:
            return cls()
        if not isinstance(value, dict) or set(value) - {
            "enabled",
            "profiles",
            "source_profiles",
        }:
            raise ValueError(
                "action_projection expects enabled, profiles and source_profiles"
            )
        enabled = value.get("enabled", False)
        profiles = value.get("profiles", [])
        mapping = value.get("source_profiles", {})
        if type(enabled) is not bool:
            raise ValueError("action_projection.enabled must be boolean")
        if not isinstance(profiles, (list, tuple)) or any(
            not isinstance(name, str) or not name.strip() or name != name.strip()
            for name in profiles
        ):
            raise ValueError(
                "action_projection.profiles must be an ordered list of nonempty names"
            )
        if len(profiles) != len(set(profiles)):
            raise ValueError("action_projection.profiles must be unique")
        if not isinstance(mapping, dict) or any(
            not isinstance(source, str)
            or not source.strip()
            or source != source.strip()
            or not isinstance(profile, str)
            or profile not in profiles
            for source, profile in mapping.items()
        ):
            raise ValueError(
                "action_projection.source_profiles must map source names to declared profiles"
            )
        if enabled and (not profiles or not mapping):
            raise ValueError(
                "Enabled action_projection requires profiles and source_profiles"
            )
        return cls(enabled, tuple(profiles), dict(mapping))

    def validate_sources(self, sources: Iterable[str]) -> None:
        """Require exact population coverage only when routing is enabled.

        Provenance:
            Extracted from archived NOE source::ActionProjection.validate_sources; see module
            provenance (F055).
        """
        if not self.enabled:
            return
        sources = set(sources)
        missing = sources - self.source_profiles.keys()
        extra = self.source_profiles.keys() - sources
        if missing or extra:
            raise ValueError(
                f"action_projection source coverage differs: missing={sorted(missing)}, extra={sorted(extra)}"
            )

    def for_sources(
        self, sources: list[str] | tuple[str, ...]
    ) -> tuple[str, ...] | None:
        """Route the actual returned samples, including recovery replacements.

        Provenance:
            Extracted from archived NOE source::ActionProjection.for_sources; see module provenance
            (F055).
        """
        if not self.enabled:
            return None
        if (
            not isinstance(sources, (list, tuple))
            or not sources
            or any(
                not isinstance(source, str) or source not in self.source_profiles
                for source in sources
            )
        ):
            raise ValueError(
                "action_projection requires a mapped source for every batch item"
            )
        return tuple(self.source_profiles[source] for source in sources)
