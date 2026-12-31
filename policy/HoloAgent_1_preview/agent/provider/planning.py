"""Tool-free text/image exchanges over supported model protocols."""

import base64
import json
from dataclasses import dataclass

from XPolicyLab.policy.HoloAgent_1_preview.agent.context.prompt import Prompt
from XPolicyLab.policy.HoloAgent_1_preview.agent.context.subtask_plan import PlanningMessage
from XPolicyLab.policy.HoloAgent_1_preview.agent.provider.client import ModelClient


@dataclass(frozen=True)
class PlanningReply:
    text: str
    usage: dict


def planning_request(prompt: Prompt, *, model: str, protocol: str, reasoning_effort: str,
                     history: tuple[PlanningMessage, ...] = ()) -> dict:
    messages = (*history, PlanningMessage("user", prompt.user, tuple(prompt.images)))
    inputs = [_message_content(message, protocol) for message in messages]
    if protocol == "responses":
        body = {"model": model, "instructions": prompt.system or "", "stream": False,
                "tools": [], "tool_choice": "none", "max_output_tokens": 128_000,
                "input": inputs}
        if reasoning_effort != "none":
            body["reasoning"] = {"effort": reasoning_effort}
        return body
    if protocol == "messages":
        return {"model": model, "system": prompt.system or "", "stream": False, "max_tokens": 4096,
                "messages": inputs}
    raise ValueError(f"subtask_plan does not support protocol {protocol!r}")


def _message_content(message: PlanningMessage, protocol: str) -> dict:
    text_type = "text" if protocol == "messages" else (
        "output_text" if message.role == "assistant" else "input_text")
    content = [{"type": text_type, "text": message.text}]
    for image in message.images:
        data = base64.b64encode(image.data).decode("ascii")
        content.append({"type": "image", "source": {"type": "base64", "media_type": image.mime_type, "data": data}}
                       if protocol == "messages" else
                       {"type": "input_image", "image_url": f"data:{image.mime_type};base64,{data}"})
    return {"role": message.role, "content": content}


def planning_reply(body: bytes, protocol: str) -> PlanningReply:
    payload = json.loads(body)
    texts = []
    if protocol == "responses":
        if payload.get("status") != "completed":
            raise ValueError("Planner response is not completed")
        for item in payload.get("output", []):
            if item.get("type") == "reasoning":
                continue
            if item.get("type") != "message" or item.get("role") != "assistant":
                raise ValueError("Tool calls and non-message planner outputs are forbidden")
            for block in item.get("content", []):
                if block.get("type") != "output_text":
                    raise ValueError("Planner refused or returned non-text content")
                texts.append(block["text"])
    elif protocol == "messages":
        if payload.get("stop_reason") != "end_turn":
            raise ValueError("Planner response must end normally without tools or truncation")
        for block in payload.get("content", []):
            if block.get("type") in {"thinking", "redacted_thinking"}:
                continue
            if block.get("type") != "text":
                raise ValueError("Tool calls and non-text planner outputs are forbidden")
            texts.append(block["text"])
    else:
        raise ValueError(f"Unsupported planning protocol {protocol!r}")
    text = "".join(texts)
    if not text.strip():
        raise ValueError("Planner returned no decision")
    return PlanningReply(text=text, usage=payload.get("usage") or {})


def request_plan(client: ModelClient, prompt: Prompt, *, model: str, api_key: str | None,
                 reasoning_effort: str, history: tuple[PlanningMessage, ...] = ()) -> PlanningReply:
    protocol = client.protocol.name
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        if protocol == "messages":
            headers["x-api-key"] = api_key
    if protocol == "messages":
        headers["anthropic-version"] = "2023-06-01"
    response = client.request(planning_request(prompt, model=model, protocol=protocol,
                                              reasoning_effort=reasoning_effort, history=history), headers=headers)
    if not 200 <= response.status < 300:
        raise RuntimeError(f"Planner HTTP request failed: {response.status}")
    return planning_reply(response.body, protocol)
