"""Episode-local named 3D geometric reference store."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from knowin_agent.core.se3 import finite_vector


@dataclass
class Reference:
    """A measured 3D point or pose remembered during the current episode."""

    name: str
    xyz: np.ndarray
    kind: str = "point"
    meta: dict[str, Any] = field(default_factory=dict)
    tick: int = 0
    obs_id: str = ""

    @property
    def position(self) -> np.ndarray:
        return self.xyz.copy()

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "xyz": [round(float(v), 4) for v in self.xyz],
            "kind": self.kind,
            "tick": int(self.tick),
            "obs_id": self.obs_id,
        }
        if self.meta:
            out["meta"] = dict(self.meta)
        return out


class EpisodeMemory:
    """Strictly episode-local named geometric memory (never persisted across episodes)."""

    def __init__(self) -> None:
        self._refs: dict[str, Reference] = {}
        self._counter: int = 0

    def next_id(self, prefix: str = "r") -> str:
        self._counter += 1
        return f"{prefix}{self._counter}"

    def remember(
        self,
        name: str,
        xyz: Any,
        *,
        kind: str = "point",
        meta: Optional[dict[str, Any]] = None,
        tick: int = 0,
        obs_id: str = "",
    ) -> Reference:
        clean = str(name).strip()
        if not clean:
            raise ValueError("reference name must be non-empty")
        vec = finite_vector(xyz, 3, f"reference {clean!r}")
        ref = Reference(
            name=clean,
            xyz=vec.copy(),
            kind=str(kind),
            meta=dict(meta or {}),
            tick=int(tick),
            obs_id=str(obs_id),
        )
        self._refs[clean] = ref
        return ref

    def get(self, name: str) -> Optional[Reference]:
        return self._refs.get(str(name).strip())

    def resolve_xyz(self, value: Any) -> np.ndarray:
        if isinstance(value, str):
            ref = self.get(value)
            if ref is None:
                raise KeyError(f"unknown remembered reference {value!r}")
            return ref.position
        if isinstance(value, Reference):
            return value.position
        if isinstance(value, dict):
            for key in ("xyz", "center_xyz", "midpoint_xyz", "position"):
                if key in value and value[key] is not None:
                    return finite_vector(value[key], 3, key)
        return finite_vector(value, 3, "xyz")

    def invalidate(self, name: Optional[str] = None) -> None:
        if name is None:
            self._refs.clear()
        else:
            self._refs.pop(str(name).strip(), None)

    def summary(self) -> dict[str, dict[str, Any]]:
        return {k: v.as_dict() for k, v in self._refs.items()}

    def clear(self) -> None:
        self._refs.clear()
        self._counter = 0
