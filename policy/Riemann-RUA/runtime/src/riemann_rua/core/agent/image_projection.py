"""Reuse exact images within one selected outbound message list."""

import re


_PICTURE_CAPTION = re.compile(r"^\[picture (\d+): ")


def deduplicate_image_messages(messages):
    """Keep the first retained payload and leave each picture's caption in place.

    The caller must pass the selected history, so a reference always points to
    an earlier image in the same request. Conversation emits a canonical JPEG
    data URI, whose exact equality includes any rendered crop and overlays.
    """
    seen = {}
    result = []
    duplicates = 0
    for message in messages:
        content = message.get("content")
        if message.get("role") != "user" or not isinstance(content, list):
            result.append(message)
            continue
        parts = []
        for index, part in enumerate(content):
            if index and isinstance(part, dict) and part.get("type") == "image_url":
                image = part.get("image_url")
                previous = content[index - 1]
                if (not isinstance(image, dict) or set(image) - {"url", "detail"}
                        or not isinstance(previous, dict) or previous.get("type") != "text"):
                    parts.append(part)
                    continue
                url = image.get("url", "")
                detail = image.get("detail")
                text = previous.get("text")
                caption = _PICTURE_CAPTION.match(text) if isinstance(text, str) else None
                if caption and isinstance(url, str) and url.startswith("data:image/jpeg;base64,") and (
                    detail is None or isinstance(detail, str)
                ):
                    number = caption.group(1)
                    key = (url, detail)
                    if key in seen:
                        part = {"type": "text", "text": f"[Picture {number} has the same image pixels as "
                                f"picture {seen[key]}, attached earlier in this request.]"}
                        duplicates += 1
                    else:
                        seen[key] = number
            parts.append(part)
        result.append({**message, "content": parts})
    return (result if duplicates else messages), duplicates
