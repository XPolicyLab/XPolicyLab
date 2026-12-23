"""Image retention for the subtask cell executor's outgoing history."""

IMAGE_TYPES = {"input_image", "image"}
MAX_CELL_IMAGES = 50


def forget_assignment_images(message: dict) -> None:
    message["content"] = [block for block in message["content"] if block["type"] not in IMAGE_TYPES]


def bound_cell_images(history: list[dict]) -> None:
    """Preserve user and current assignment images; shed oldest receipt images first."""
    protected = 0
    receipts = []
    for item in history:
        if item.get("type") == "function_call_output" and isinstance(item["output"], list):
            receipts.append(item["output"])
        content = item.get("content")
        if isinstance(content, list):
            for block in content:
                if block["type"] in IMAGE_TYPES:
                    protected += 1
                elif block["type"] == "tool_result" and isinstance(block["content"], list):
                    receipts.append(block["content"])
    if protected > MAX_CELL_IMAGES:
        raise ValueError(f"Cell request requires {protected} user/current scene images; limit is {MAX_CELL_IMAGES}")
    excess = protected + sum(block["type"] in IMAGE_TYPES for blocks in receipts for block in blocks) - MAX_CELL_IMAGES
    for blocks in receipts:
        if excess <= 0:
            break
        kept = []
        for block in blocks:
            if excess and block["type"] in IMAGE_TYPES:
                excess -= 1
            else:
                kept.append(block)
        blocks[:] = kept
