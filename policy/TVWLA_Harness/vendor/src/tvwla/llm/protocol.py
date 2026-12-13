"""VLM client protocol and strict JSON extraction helpers."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional, Protocol

import numpy as np


class VLMClientProtocol(Protocol):
    """Decoupled interface for frozen VLM perception and SkillPlan reasoning."""

    def infer_json(
        self,
        prompt: str,
        image: Optional[np.ndarray | str] = None,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]: ...


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Robustly extract the first valid JSON object from an LLM response string."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty response text from VLM.")

    # 1. Direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fence
    m = _FENCE_RE.search(text)
    if m:
        parsed = json.loads(m.group(1))
        if isinstance(parsed, dict):
            return parsed

    # 3. Balanced brace scan
    start = text.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    parsed = json.loads(text[start : i + 1])
                    if isinstance(parsed, dict):
                        return parsed
                    break

    raise ValueError(f"No valid JSON object found in VLM output: {text[:240]}")
