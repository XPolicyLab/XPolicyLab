"""Optional observation services, created only when a profile is selected."""

from __future__ import annotations

import importlib
from typing import Any

from twin_rua.observation.hub import (
    InsightRecord,
    InsightStore,
    ObservationData,
    ObservationHub,
    ObservationProvider,
    ObservationSnapshot,
    ObservationStore,
)


def load_observation_profile(name: str) -> Any:
    """Load an optional observation profile independently of integration registration."""
    module = importlib.import_module(f"twin_rua.integrations.{name}")
    if not callable(getattr(module, "create_observation_profile", None)):
        raise ValueError(
            f"observation profile twin_rua.integrations.{name} is missing create_observation_profile()"
        )
    return module

__all__ = [
    "InsightRecord",
    "InsightStore",
    "ObservationData",
    "ObservationHub",
    "ObservationProvider",
    "ObservationSnapshot",
    "ObservationStore",
]
