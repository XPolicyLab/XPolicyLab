"""Deterministic offline VLM/LLM stub for unit tests and fast simulation benchmarks."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import numpy as np


class DeterministicFallbackVLM:
    """Offline VLM implementation delegating to an optional scene-oracle callback."""

    def __init__(self, handler: Optional[Callable[[str, Optional[np.ndarray | str]], Dict[str, Any]]] = None) -> None:
        self._handler = handler

    def infer_json(
        self,
        prompt: str,
        image: Optional[np.ndarray | str] = None,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self._handler is not None:
            return self._handler(prompt, image)
        # Safe generic fallback payload
        return {
            "shape_id": 2,
            "dims": [0.07, 0.06, 0.06],
            "stiffness": 0.75,
            "weight_level": 0.35,
            "friction_prior": 0.65,
            "confidence": 0.90,
        }
