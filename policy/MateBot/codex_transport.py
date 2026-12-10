"""Call GPT-6.2 Astra via a local Codex App Server with saved authentication."""
import json
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
import time

MODEL = "gpt-6.2-astra"
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["op", "arguments_json"],
    "properties": {
        "op": {"type": "string", "enum": ["observe", "project", "locate", "remember", "recall", "pick", "submit"]},
        "arguments_json": {"type": "string"},
    },
}


def choose_action(executable, log_root, items, instructions, tool, effort, timeout):
    content = list(items[0]["content"])
    history = [{key: item[key] for key in ("type", "arguments", "output") if key in item}
               for item in items[1:]]
    if history:
        content.append({"type": "input_text", "text": "This frame's tool history: " + json.dumps(history)})
    with tempfile.TemporaryDirectory(prefix="matebot-codex-frame-") as isolated:
        choice, receipt = _turn(executable, Path(isolated), content, instructions, tool, effort,
                                timeout, log_root / "codex-stderr.log")
    args = json.loads(choice["arguments_json"])
    if not isinstance(args, dict):
        raise ValueError("Codex must return an object as tool arguments")
    args["op"] = choice["op"]
    return args, receipt


def _turn(executable, root, content, instructions, tool, effort, timeout, stderr_path):
    env = dict(os.environ)
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN", "OPENAI_BASE_URL"):
        env.pop(key, None)
    argv = [executable, "app-server", "--stdio",
            "--disable", "shell_tool", "--disable", "multi_agent", "--disable", "multi_agent_v2",
            "--disable", "apps", "-c", "mcp_servers={}", "-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0"]
    with stderr_path.open("a") as stderr, subprocess.Popen(
        argv, cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=stderr, text=True, bufsize=1,
    ) as process:
        lines = queue.Queue()

        def read():
            for line in process.stdout:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=read, daemon=True).start()
        deadline = time.monotonic() + timeout

        def send(msg):
            process.stdin.write(json.dumps(msg, separators=(",", ":")) + "\n")
            process.stdin.flush()

        def receive():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Codex App Server timed out")
            line = lines.get(timeout=remaining)
            if line is None:
                raise RuntimeError("Codex App Server exited before turn completion")
            return json.loads(line)

        def call(identity, method, params):
            send({"id": identity, "method": method, "params": params})
            while True:
                msg = receive()
                if msg.get("id") == identity:
                    if "error" in msg:
                        raise RuntimeError(f"{method}: {msg['error']['message']}")
                    return msg["result"]

        try:
            call(1, "initialize", {"clientInfo": {"name": "matebot", "version": "1.0.0"}})
            send({"method": "initialized", "params": {}})
            account = call(2, "account/read", {"refreshToken": False}).get("account")
            if not account or account.get("type") != "chatgpt":
                raise RuntimeError("Codex did not resolve the existing ChatGPT login")
            catalog=call(5,"model/list", {"limit":100,"includeHidden":True})["data"]
            catalog_has_exact=any(model.get("model")==MODEL for model in catalog)
            started = call(3, "thread/start", {
                "model": MODEL, "cwd": str(root), "approvalPolicy": "never",
                "sandbox": "read-only", "ephemeral": True,
                "developerInstructions": instructions + "\nAvailable tool schema: " + json.dumps(tool) +
                "\nReturn a single call as op plus arguments_json, which excludes op. "
                "Use only the supplied episode data and previous tool replies.",
            })
            if started.get("model") != MODEL or started.get("modelProvider") != "openai":
                raise RuntimeError("Codex did not resolve GPT-6.2 Astra on the OpenAI provider")
            proof=dict(auth_type="chatgpt",requested_model=MODEL,resolved_model=started.get("model"),
                       provider=started.get("modelProvider"),catalog_has_exact=catalog_has_exact,
                       instruction_sources=len(started.get("instructionSources",[])))
            (stderr_path.parent/"codex-session-model.json").write_text(json.dumps(proof,indent=2)+"\n")
            allowed_global = Path.home() / ".codex" / "AGENTS.md"
            sources = [Path(source) for source in started.get("instructionSources", [])]
            if any(path != allowed_global for path in sources):
                raise RuntimeError("Unexpected instruction files in isolated Codex session")
            thread_id = started["thread"]["id"]
            inputs = []
            for item in content:
                if item["type"] == "input_text":
                    inputs.append({"type": "text", "text": item["text"], "text_elements": []})
                elif item["type"] == "input_image":
                    inputs.append({"type": "image", "url": item["image_url"]})
            turn = call(4, "turn/start", {
                "threadId": thread_id, "model": MODEL, "effort": effort, "input": inputs,
                "outputSchema": SCHEMA,
            })["turn"]
            answer = None
            usage = None
            while True:
                msg = receive()
                method = msg.get("method", "")
                params = msg.get("params", {})
                if "id" in msg:
                    send({"id": msg["id"], "error": {"code": -32000, "message": "No interactive tools allowed"}})
                if "reroute" in method.lower():
                    raise RuntimeError("Codex emitted a model reroute")
                if method == "item/completed":
                    item = params["item"]
                    if item["type"] == "agentMessage":
                        answer = item["text"]
                    elif item["type"] not in ("userMessage", "reasoning"):
                        raise RuntimeError(f"Unexpected Codex item: {item['type']}")
                elif method == "thread/tokenUsage/updated":
                    usage = params.get("tokenUsage")
                elif method == "turn/completed":
                    end = params["turn"]
                    if end["id"] != turn["id"] or end["status"] != "completed" or not answer:
                        raise RuntimeError(f"Codex turn did not complete: {end.get('status')} {end.get('error')}")
                    node = json.loads(answer)
                    return node, {
                        "authentication": "chatgpt", "provider": started["modelProvider"],
                        "requested_model": MODEL, "resolved_model": started["model"],
                        "thread_id": thread_id, "turn_id": turn["id"], "status": end["status"],
                        "usage": usage, "reasoning_effort": effort, "images": 3,
                        "returned_node": node, "catalog_has_exact": catalog_has_exact,
                    }
        finally:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
