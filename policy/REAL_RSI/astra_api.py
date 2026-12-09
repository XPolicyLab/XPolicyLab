"""Image reasoning through the Astra Responses API."""
import base64
import json
import os
from urllib.request import Request, urlopen


def model_name():
    return os.getenv("ASTRA_MODEL", "gpt-6-astra")


def api_key():
    return os.getenv("ASTRA_API_KEY") or os.getenv("ARK_API_KEY") or os.getenv("ARK_API_KEY_BACKUP")


def responses(payload):
    key = api_key()
    if not key:
        raise RuntimeError("Set ASTRA_API_KEY or ARK_API_KEY for Astra")
    base = os.getenv("ASTRA_BASE_URL") or os.getenv("SWEEP_ASTRA_BASE_URL", "https://aidp.bytedance.net/api/modelhub/online")
    request = Request(base.rstrip("/") + "/responses", data=json.dumps(payload).encode(),
                      headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urlopen(request, timeout=None) as reply:
        return json.load(reply)


def landmarks(png, prompt):
    content = [{"type": "input_text", "text": prompt},
               {"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(png).decode()}]
    payload = {"model": model_name(), "input": [{"role": "user", "content": content}]}
    output = responses(payload)["output"]
    answer = "".join(part["text"] for message in output for part in message.get("content", [])
                     if part.get("type") == "output_text").strip()
    if answer.startswith("```") and answer.endswith("```"):
        answer = "\n".join(answer.splitlines()[1:-1])
    return json.loads(answer)
