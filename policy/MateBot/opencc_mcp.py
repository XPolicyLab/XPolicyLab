"""Use the installed OpenCC CLI to dispatch a single registered Action."""

from contextlib import contextmanager
from itertools import count
import json
import os
import queue
import subprocess
import threading
import time

CODE = """const r = await $.tool.Action({action: "frame-action", args: params.args});
if (!r.success) return {error: r.stderr || "Action failed"};
return JSON.parse(r.stdout);"""


@contextmanager
def opencc_session(executable, work, timeout):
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
            ids = count(2)

            def call(name, arguments):
                response = request(next(ids), "tools/call", {"name": name, "arguments": arguments})
                payload = response["content"][0]["text"]
                if response.get("isError"):
                    raise RuntimeError(f"OpenCC {name}: {payload}")
                return json.loads(payload)

            yield call
        finally:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            reader.join(timeout=1)


def native_action(call, args):
    result = call("CodeRun", {"code": CODE, "uses": ["Action"],
                              "params": {"args": args}, "timeoutMs": 20000})
    if not result.get("success") or result.get("toolCalls") != 1:
        raise RuntimeError(result.get("error") or "OpenCC must execute one registered Action")
    return result["runId"], result["result"]


def measure_with_codeact(call, work, args):
    """Execute the same public measurement kernel through native CodeAct."""
    encoded = json.dumps(args, allow_nan=False)
    program = (
        "from pathlib import Path\nimport json, os\n"
        f"work = Path({str(work)!r})\n"
        "os.environ['MATEBOT_ACTION_INPUT'] = str(work)\n"
        "source = work / '.claude/action/frame-action.py'\n"
        "action = {'__name__': 'frame_action'}\n"
        "exec(compile(source.read_text().split('---', 2)[2], str(source), 'exec'), action)\n"
        "print(json.dumps(action['run'](json.loads(" + repr(encoded) + "))))\n"
    )
    result = call("CodeAct", {"code": program, "language": "python", "timeoutMs": 10000})
    if not result.get("success"):
        raise ValueError((result.get("stderr") or "CodeAct could not measure the landmark").strip().splitlines()[-1])
    return json.loads(result["stdout"])


def validate_vauto(call, graph, feedback):
    """Validate the actual ordered phases and the observation branch in native Vauto."""
    phases = [
        {"id": f"phase{i}", "type": "tool", "skill": "step", "config": {"segment": node}}
        for i, node in enumerate(graph["nodes"])
    ]
    route = {"id": "review", "type": "router", "routerField": "finding",
             "inputs": {"finding": feedback["finding"]}, "outputs": {"finding": "string"}}
    failure = {"id": "reobserve", "type": "end", "outcome": "failure"}
    edges = [[a["id"], b["id"]] for a, b in zip(phases, phases[1:])]
    branch = {"from": "review", "routerField": "finding", "routes": {
        "verified": phases[0]["id"], "recover": phases[0]["id"], "initial": phases[0]["id"],
        "unclear": "reobserve"}, "default": "reobserve"}
    result = call("Vauto", {"action": "validate", "graph": {
        "id": "frame-motion", "nodes": [route, *phases, failure], "edges": edges,
        "conditionalEdges": [branch]}})
    if not result["ok"]:
        raise ValueError(f"Vauto rejected the phase graph: {result.get('data', result['summary'])}")
    return result["summary"]
