"""Shared artifact storage and remote artifact mirroring."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from XPolicyLab.policy.HoloAgent_1_preview.agent.artifacts.mirror import RemoteArtifactMirror

__all__ = ["RemoteArtifactMirror"]


def __getattr__(name: str) -> type[RemoteArtifactMirror]:
    if name != "RemoteArtifactMirror":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from XPolicyLab.policy.HoloAgent_1_preview.agent.artifacts.mirror import RemoteArtifactMirror

    globals()[name] = RemoteArtifactMirror
    return RemoteArtifactMirror
