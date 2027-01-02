"""SGLang chat client and the two planner outputs used by the robot."""

import json
import os
import re

import httpx


def _section(text: str, name: str) -> str:
    """Extract a single complete tag without changing its contents."""
    opening, closing = f"<{name}>", f"</{name}>"
    if text.count(opening) != 1 or text.count(closing) != 1:
        return ""
    body, end, _ = text.partition(opening)[2].partition(closing)
    return body if end else ""


def _memory_field(body: str) -> str | None:
    """Read one explicit root field even if an unrelated JSON field is malformed."""
    body = body.strip()
    if not body.startswith("{") or not body.endswith("}"):
        return None
    # Skip quoted text and nested slot structures. Never take a nested or
    # duplicate trigger as an instruction to write a frame.
    stack = []
    memory = None
    for token in re.finditer(r'"(?:[^"\\]|\\.)*"|["{}\[\]]', body):
        part = token[0]
        if part in ("{", "["):
            stack.append("}" if part == "{" else "]")
        elif part in ("}", "]"):
            if not stack or stack.pop() != part or (not stack and token.end() != len(body)):
                return None
        elif part == '"':
            return None
        elif len(stack) == 1:
            try:
                key = json.loads(part)
            except ValueError:
                return None
            if key == "memory":
                if not body[: token.start()].rstrip().endswith(("{", ",")):
                    if body[token.end() :].lstrip().startswith(":"):
                        return None
                    continue
                value = re.match(r'\s*:\s*"(NEW|KEEP|NONE)"\s*(?=[,}])', body[token.end() :])
                if not value or memory is not None:
                    return None
                memory = value[1]
    return memory if not stack else None


def parse_decision(text: str) -> tuple[str, bool]:
    """Require one executable instruction, independently of optional memory metadata."""
    if not isinstance(text, str):
        raise TypeError("Missing VLM response content")
    answer = text.rsplit("</think>", 1)[-1]
    instruction = _section(answer, "instruction")
    nested = any("<instruction>" in _section(answer, name) for name in ("plan", "decision"))
    if nested or "<think>" in answer or not instruction.strip() or "<" in instruction or ">" in instruction:
        raise ValueError("Expected a single nonempty VLM instruction")
    return instruction, _memory_field(_section(answer, "decision")) == "NEW"


class VLMClient:
    """Send multimodal prompts to an independently served Qwen4 model."""

    def __init__(self, config: dict) -> None:
        self.endpoint = config["vlm_endpoint"]
        self.model = config["vlm_model"]
        self.timeout = config["vlm_timeout_s"]
        key = os.getenv("VLM_API_KEY")
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}

    def plan(self, messages: list[dict]) -> tuple[str, bool]:
        """Return the subtask and whether the current frame should be remembered."""
        response = httpx.post(
            self.endpoint,
            json={
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": 512,
                "reasoning_effort": "low",
                "stream": False,
            },
            headers=self.headers,
            timeout=self.timeout,
            trust_env=False,
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError(f"Incomplete VLM response: {choice['finish_reason']}")
        return parse_decision(choice["message"]["content"])
