"""Use the installed OpenCC CLI to dispatch a single registered Action."""

import json
import os
import queue
import subprocess
import threading
import time

CODE = """const r = await $.tool.Action({action: "frame-action", args: params.args});
if (!r.success) return {error: r.stderr || "Action failed"};
return JSON.parse(r.stdout);"""


def dispatch(executable, work, args, timeout):
    env = {
        "HOME": str(work),
        "PATH": os.environ.get("PATH", os.defpath),
        "MATEBOT_ACTION_INPUT": str(work),
        "OPENCC_CODERUN_TRACE_DIR": str(work / "coderun"),
    }
    deadline = time.monotonic() + timeout
    with subprocess.Popen(
        [executable, "mcp", "serve"], cwd=work, env=env, text=True,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ) as process:
        output = queue.Queue()

        def receive_lines():
            for line in process.stdout:
                output.put(line)
            output.put(None)

        reader = threading.Thread(target=receive_lines, daemon=True)
        reader.start()

        def send(message):
            process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
            process.stdin.flush()

        def request(rpc_id, method, params):
            send({"id": rpc_id, "method": method, "params": params})
            while True:
                try:
                    line = output.get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty:
                    raise TimeoutError(f"OpenCC timed out during {method}") from None
                if line is None:
                    raise RuntimeError(f"OpenCC exited before replying to {method}")
                message = json.loads(line)
                if message.get("id") == rpc_id:
                    if "error" in message:
                        raise RuntimeError(f"OpenCC {method}: {message['error']['message']}")
                    return message["result"]

        try:
            request(1, "initialize", {
                "protocolVersion": "2024-11-05", "capabilities": {},
                "clientInfo": {"name": "MateBot", "version": "0.1"},
            })
            send({"method": "notifications/initialized"})
            response = request(2, "tools/call", {
                "name": "CodeRun",
                "arguments": {"code": CODE, "uses": ["Action"], "params": {"args": args}, "timeoutMs": 20000},
            })
            if response.get("isError"):
                raise RuntimeError("OpenCC CodeRun MCP request failed")
            result = json.loads(response["content"][0]["text"])
            if not result.get("success") or result.get("toolCalls") != 1:
                raise RuntimeError(result.get("error") or "OpenCC must execute exactly one registered Action")
            return {"action": "frame-action", "run_id": result["runId"], "result": result["result"]}
        finally:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            reader.join(timeout=1)
