"""Complete decision/feedback blocks for tool-free multimodal conversations."""

from __future__ import annotations

import copy

from XPolicyLab.policy.HoloAgent_1_preview.agent.context.history import ContextBlock, ContextRequest


def build_blocks(request: ContextRequest) -> list[ContextBlock]:
    if request.wire_format not in {"responses", "messages"}:
        raise ValueError("Tool-free sliding windows require Responses or Messages")
    if request.body.get("tools") or request.body.get("previous_response_id"):
        raise ValueError("Tool-free sliding windows prohibit tools and server-side history")
    items = request.items
    if not items or len(items) % 2 != 1:
        raise ValueError("Tool-free history must end with observed user feedback")
    for index, item in enumerate(items):
        expected = "user" if index % 2 == 0 else "assistant"
        if not isinstance(item, dict) or item.get("role") != expected or item.get("type", "message") != "message":
            raise ValueError("Tool-free history must alternate user and assistant messages")
        content = item.get("content")
        allowed = {"text"} if request.wire_format == "messages" else {"input_text", "output_text"}
        if expected == "user":
            allowed.add("image" if request.wire_format == "messages" else "input_image")
        if not isinstance(content, list) or any(
            not isinstance(block, dict) or block.get("type") not in allowed for block in content
        ):
            raise ValueError("Tool-free history accepts only text and user observations")
    blocks = [ContextBlock(item_ids=("item_0000",), items=(items[0],), kind="user", pinned=True)]
    for index in range(1, len(items), 2):
        pair = items[index:index + 2]
        blocks.append(ContextBlock(
            item_ids=(f"item_{index:04d}", f"item_{index + 1:04d}"), items=pair,
            kind="assistant_turn", pinned=index + 2 == len(items),
            observation=any(block.get("type") in {"input_image", "image"} for block in pair[1]["content"]),
        ))
    return blocks


def evict_old_images(request: ContextRequest, *, keep_n: int, batch_size: int) -> tuple[ContextRequest, int]:
    positions = [(index, offset) for index, item in enumerate(request.items)
                 for offset, block in enumerate(item["content"])
                 if block.get("type") in {"input_image", "image"}]
    latest = sum(index == len(request.items) - 1 for index, _ in positions)
    count = max(0, len(positions) - max(keep_n, latest)) // batch_size * batch_size
    if not count:
        return request, 0
    items = copy.deepcopy(list(request.items))
    for index, offset in positions[:count]:
        items[index]["content"][offset] = {
            "type": "text" if request.wire_format == "messages" else "input_text",
            "text": f"[historical observation image omitted: message={index}, image={offset}]",
        }
    return request.with_items(items), count
