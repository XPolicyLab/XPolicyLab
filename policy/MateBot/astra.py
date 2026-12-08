"""Run Astra on the guarded camera packet and dispatch an OpenCC frame Action."""

from __future__ import annotations

import base64
from importlib import import_module
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .frame_action import validate_nodes

MODEL = "gpt-6.2-astra"
HERE = Path(__file__).resolve().parent
INSTRUCTIONS = (
    "Use the official instruction and current observations to select the next control segment. "
    "Use the available action interface and reobserve between segments. "
    "World positions are in metres. Grip 0 is closed and 1 is open. "
    "For a stationary interface check, submit a segment that preserves the current gripper value."
)
TOOL = {
    "type": "function", "name": "frame_action", "strict": False,
    "description": "Call OpenCC CodeRun and the registered frame-action on this frame.",
    "parameters": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["observe", "submit"]},
            "nodes": {"type": "array", "items": {
                "type": "object", "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "xyz": {"type": "array", "items": {"type": "number"}},
                    "q": {"type": "array", "items": {"type": "number"}},
                    "steps": {"type": "integer", "minimum": 1, "maximum": 32},
                    "yaw": {"type": "number"}, "tilt": {"type": "number"},
                    "grip": {"type": "number", "minimum": 0, "maximum": 1},
                    "mode": {"type": "string", "enum": ["line"]},
                }, "required": ["arm", "steps"], "additionalProperties": False,
            }},
        },
        "required": ["op"],
        "additionalProperties": False,
    },
}


class AstraPlanner:
    def __init__(self, root):
        self.root = Path(root)
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("MateBot Astra requires OPENAI_API_KEY in the policy server environment")
        self.bun = shutil.which(os.environ.get("MATEBOT_BUN", "bun"))
        src = os.environ.get("OPENCC_SRC")
        if not self.bun or not src:
            raise ValueError("MateBot Astra requires Bun and OPENCC_SRC pointing at OpenCC's source")
        self.opencc = Path(src).resolve()
        for tool in ("ActionTool", "CodeRunTool"):
            if not (self.opencc / "tools" / tool / f"{tool}.ts").is_file():
                raise ValueError(f"OpenCC source does not contain {tool}")
        self.episode = None
        self.motion_compiler = None
        if os.environ.get("EVAL_ENV_TYPE") != "debug":
            module = os.environ.get("MATEBOT_MOTION_PLUGIN")
            if not module:
                raise ValueError("Set MATEBOT_MOTION_PLUGIN to a module exposing compile_graph")
            self.motion_compiler = import_module(module).compile_graph
        self.effort = os.environ.get("MATEBOT_ASTRA_REASONING", "medium")
        if self.effort not in {"low", "medium", "high", "xhigh", "max"}:
            raise ValueError("Unsupported reasoning effort for GPT-6.2 Astra")

    def _start(self, episode, state):
        self.episode = episode
        self.work = Path(tempfile.mkdtemp(prefix=f"astra-{episode}-", dir=self.root))
        registry = self.work / ".claude" / "action"
        registry.mkdir(parents=True)
        source = (HERE / "frame_action.py").read_text()
        (registry / "frame-action.py").write_text(
            "---\nname: frame-action\nlanguage: python\n"
            "description: Read the frame and submit a motion graph.\n---\n" + source
        )
        self.start_state = state
        self.last_motion = None

    def _response(self, items, episode, step, timeout):
        body = {
            "model": MODEL, "store": False, "instructions": INSTRUCTIONS, "input": items,
            "tools": [TOOL], "tool_choice": "required", "parallel_tool_calls": False,
            "reasoning": {"effort": self.effort}, "include": ["reasoning.encrypted_content"],
            "max_output_tokens": 3000,
        }
        request = Request(
            "https://api.openai.com/v1/responses", data=json.dumps(body, allow_nan=False).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout) as reply:
                data = json.load(reply)
                request_id = reply.headers.get("x-request-id")
        except HTTPError as exc:
            request_id = exc.headers.get("x-request-id")
            try:
                code = json.load(exc).get("error", {}).get("code")
            except (ValueError, AttributeError):
                code = None
            if not isinstance(code, str) or not re.fullmatch(r"[a-z0-9_]{1,80}", code):
                code = "unclassified"
            self._log("responses-errors.jsonl", {
                "episode": episode, "step": step, "requested_model": MODEL,
                "status": exc.code, "code": code, "request_id": request_id,
            })
            raise RuntimeError(f"OpenAI Responses HTTP {exc.code} ({code}), request ID {request_id}") from None
        actual = data.get("model")
        exact = isinstance(actual, str) and re.fullmatch(
            r"gpt-6\.2-astra(?:-\d{4}-\d{2}-\d{2})?", actual
        )
        if not exact or not data.get("id") or data.get("status") != "completed":
            raise RuntimeError(f"Unverified or incomplete Astra response: {actual!r}, {data.get('status')!r}")
        previous = getattr(self, "resolved_model", actual)
        if actual != previous:
            raise RuntimeError(f"Astra response model changed during evaluation: {previous} -> {actual}")
        self.resolved_model = actual
        self._log("responses.jsonl", {
            "episode": episode, "step": step, "requested_model": MODEL, "response_model": actual,
            "response_id": data["id"], "request_id": request_id, "usage": data.get("usage"),
            "reasoning_effort": self.effort, "created_at": data.get("created_at"),
        })
        return data["output"]

    def _log(self, filename, row):
        with (self.root / filename).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def _action(self, args, timeout):
        if not isinstance(args, dict) or args.get("op") not in ("observe", "submit"):
            raise ValueError("Choose a supported vauto operation")
        env = {
            "HOME": str(self.work), "PATH": os.environ.get("PATH", os.defpath),
            "NODE_PATH": os.environ.get("NODE_PATH", ""),
            "OPENCC_SRC": str(self.opencc), "MATEBOT_ACTION_INPUT": str(self.work),
            "OPENCC_CODERUN_TRACE_DIR": str(self.work / "coderun"),
        }
        encoded = {key: value if isinstance(value, str) else json.dumps(value, allow_nan=False)
                   for key, value in args.items()}
        # OpenCC receives only the fixed action name and arguments. It does not
        # receive the API credential or any model-generated program text.
        result = subprocess.run(
            [self.bun, str(HERE / "opencc_action.ts")], cwd=self.work, env=env,
            input=json.dumps(encoded), capture_output=True, text=True, timeout=timeout,
        )
        if result.returncode:
            raise RuntimeError(f"OpenCC action worker exited {result.returncode}: {result.stderr[-350:]}")
        return json.loads(result.stdout)

    def _compile(self, graph, obs):
        if graph["step"] != obs["step"]:
            raise ValueError("OpenCC returned a stale motion graph")
        nodes = graph["nodes"]
        validate_nodes(nodes)
        count = sum(node["steps"] for node in nodes)
        if not 1 <= count <= 32:
            raise ValueError("A segment must contain 1 to 32 control steps")
        if self.motion_compiler is None:
            # Stub cameras and poses are synthetic. Check the stationary action
            # contract without using them as physical kinematics.
            state = obs["state"]
            for node in nodes:
                if (set(node) != {"arm", "steps", "grip"}
                        or node["grip"] != state[f"{node['arm']}_ee_joint_state"][0]):
                    raise ValueError("The interface-check scene accepts a stationary segment only")
            return {"steps": [state for _ in range(count)]}
        chunk = self.motion_compiler(graph, obs)
        if not isinstance(chunk, dict) or len(chunk.get("steps", [])) != count:
            raise ValueError("Motion plugin must return one joint control per requested step")
        return chunk

    def plan(self, episode, step, timeout):
        obs = json.loads((self.root / "obs.json").read_text())
        if (obs["episode"], obs["step"]) != (episode, step):
            raise ValueError("Stale observation for Astra")
        if self.episode != episode:
            self._start(episode, obs["state"])
        obs["initial_state"] = self.start_state
        obs["last_motion"] = self.last_motion
        graph_path = self.work / "submitted.json"
        graph_path.unlink(missing_ok=True)
        snapshot = self.work / "obs"
        snapshot.mkdir(exist_ok=True)
        public = {key: obs[key] for key in (
            "episode", "step", "instruction", "state", "observed_ee_poses_xyz_wxyz",
            "initial_state", "last_motion"
        )}
        public["cameras"] = {}
        images = []
        for name in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            if name not in obs["cameras"]:
                continue
            camera = obs["cameras"][name]
            image = (self.root / "obs" / f"{name}.jpg").read_bytes()
            (snapshot / f"{name}.jpg").write_bytes(image)
            info = {key: camera[key] for key in ("height", "width", "intrinsic_matrix") if key in camera}
            info["extrinsic_matrix"] = camera.get("extrinsic_matrix") or camera.get("extrinsics_matrix")
            public["cameras"][name] = {**info, "file": f"obs/{name}.jpg"}
            images.extend([
                {"type": "input_text", "text": name},
                {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(image).decode()},
            ])
        (self.work / "obs.json").write_text(json.dumps(public))
        items = [{"role": "user", "content": [{"type": "input_text", "text": json.dumps(public)}] + images}]
        deadline = time.monotonic() + timeout
        for _ in range(8):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Astra turn timed out")
            output = self._response(items, episode, step, min(remaining, 180))
            items.extend(output)
            calls = [item for item in output if item.get("type") == "function_call"]
            if len(calls) != 1 or calls[0]["name"] != "frame_action":
                raise RuntimeError("Astra must request exactly one supported tool per response")
            call = calls[0]
            try:
                args = json.loads(call["arguments"])
                receipt = self._action(args, max(0.1, min(30, deadline - time.monotonic())))
                self._log("opencc-actions.jsonl", {
                    "episode": episode, "step": step, "call_id": call["call_id"],
                    "operation": args["op"], "run_id": receipt["run_id"], "action": receipt["action"],
                })
                answer = receipt["result"]
                if args["op"] == "submit" and not (isinstance(answer, dict) and "error" in answer):
                    graph = json.loads(graph_path.read_text())
                    chunk = self._compile(graph, public)
                    self.last_motion = {"step": step, "nodes": graph["nodes"], "controls": len(chunk["steps"])}
                    return chunk
            except (ValueError, KeyError, TypeError) as exc:
                answer = {"error": str(exc)}
            items.append({"type": "function_call_output", "call_id": call["call_id"], "output": json.dumps(answer)})
        raise RuntimeError("Astra did not supply a valid motion segment in eight tool rounds")
