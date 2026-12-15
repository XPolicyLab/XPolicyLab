"""Run Astra on the guarded camera packet and dispatch an OpenCC frame Action."""

from __future__ import annotations

import base64
from importlib import import_module
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .frame_action import PICK_LIMIT, SEGMENT_LIMIT, run as run_frame_action, validate_nodes
from .opencc_mcp import measure_with_codeact, native_action, opencc_session, validate_vauto

MODEL = "gpt-6.2-astra"
HERE = Path(__file__).resolve().parent
INSTRUCTIONS = (
    "Use the official instruction and current observations to select the next control segment. "
    "Use the available action interface and reobserve between segments. "
    "Use project with a current RGB pixel and an estimated world height, or locate with the same visible "
    "landmark marked in two RGB views. Coordinates are native image pixels. "
    "After a motion, inspect the new images and include feedback with finding verified, recover, or unclear, "
    "and evidence describing what changed. After a meaningful subgoal, remember its observed state and "
    "remaining work before the next motion. Prioritize full Pick and release phases within the budget. "
    "World positions are in metres. Grip 0 is closed and 1 is open. "
    "For a stationary interface check, submit a segment that preserves the current gripper value."
)
TOOL = {
    "type": "function", "name": "frame_action", "strict": False,
    "description": "Use calibrated vision, episode memory, or the motion Action on this frame.",
    "parameters": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["observe", "project", "locate", "remember", "recall", "pick", "submit"]},
            "matches": {"type": "object", "additionalProperties": {
                "type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}},
            "note": {"type": "string", "maxLength": 1500},
            "feedback": {"type": "object", "additionalProperties": False,
                         "required": ["finding", "evidence"], "properties": {
                            "finding": {"enum": ["verified", "recover", "unclear"]},
                            "evidence": {"type": "string", "maxLength": 600}}},
            "camera": {"type": "string"},
            "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
            "pick": {"type": "object", "additionalProperties": False, "required": ["arm", "xyz", "yaw"],
                     "properties": {
                         "arm": {"type": "string", "enum": ["left", "right"]},
                         "xyz": {"type": "array", "items": {"type": "number"}},
                         "yaw": {"type": "number"}, "tilt": {"type": "number"},
                         "clearance_m": {"type": "number"}, "lift_m": {"type": "number"},
                         "phase_steps": {"type": "array", "items": {"type": "integer"}},
                     }},
            "nodes": {"type": "array", "items": {
                "type": "object", "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "xyz": {"type": "array", "items": {"type": "number"}},
                    "q": {"type": "array", "items": {"type": "number"}},
                    "steps": {"type": "integer", "minimum": 1, "maximum": 32},
                    "yaw": {"type": "number"}, "tilt": {"type": "number"},
                    "grip": {"type": "number", "minimum": 0, "maximum": 1},
                    "mode": {"type": "string", "enum": ["line", "transit"]},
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
        self.transport = os.environ.get("MATEBOT_ASTRA_TRANSPORT", "responses")
        if self.transport not in {"responses", "codex"}:
            raise ValueError("Choose the responses or codex transport")
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if self.transport == "responses" and not self.api_key:
            raise ValueError("MateBot Astra requires OPENAI_API_KEY in the policy server environment")
        self.codex = shutil.which(os.environ.get("MATEBOT_CODEX_BIN", "codex"))
        if self.transport == "codex" and not self.codex:
            raise ValueError("Install Codex or set MATEBOT_CODEX_BIN")
        limit = os.environ.get("MATEBOT_EPISODE_STEPS", "20" if os.environ.get("EVAL_ENV_TYPE") == "debug" else "")
        self.total_steps = int(limit) if limit else None
        if self.total_steps is not None and self.total_steps <= 0:
            raise ValueError("The episode step budget must be positive")
        backend = os.environ.get("MATEBOT_TOOL_BACKEND", "opencc" if os.environ.get("OPENCC_BIN") else "framework")
        if backend not in {"framework", "opencc"}:
            raise ValueError("Choose the framework or opencc tool backend")
        self.opencc_cli = None
        if backend == "opencc":
            self.opencc_cli = shutil.which(os.environ.get("OPENCC_BIN", "opencc"))
            if not self.opencc_cli:
                raise ValueError("Install OpenCC or point OPENCC_BIN to the CLI binary")
        self.episode = None
        self.motion_compiler = None
        if os.environ.get("EVAL_ENV_TYPE") != "debug":
            module = os.environ.get("MATEBOT_MOTION_PLUGIN", "XPolicyLab.policy.MateBot.arx_motion")
            self.motion_compiler = import_module(module).compile_graph
        self.effort = os.environ.get("MATEBOT_ASTRA_REASONING", "medium")
        if self.effort not in {"low", "medium", "high", "xhigh", "max"}:
            raise ValueError("Unsupported reasoning effort for GPT-6.2 Astra")

    def _start(self, episode, state):
        self.episode = episode
        self.work = Path(tempfile.mkdtemp(prefix=f"astra-{episode}-", dir=self.root))
        if self.opencc_cli:
            registry = self.work / ".claude" / "action"
            registry.mkdir(parents=True)
            source = (HERE / "frame_action.py").read_text()
            (registry / "frame-action.py").write_text(
                "---\nname: frame-action\nlanguage: python\n"
                "description: Read the frame and submit a motion graph.\n---\n" + source
            )
            (self.work / "visual_grounding.py").write_text((HERE / "visual_grounding.py").read_text())
        self.start_state = state
        self.last_motion = None
        self.episode_note = ""

    def _response(self, items, episode, step, timeout):
        if self.transport == "codex":
            return self._codex_response(items, episode, step, timeout)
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

    def _codex_response(self, items, episode, step, timeout):
        from .codex_transport import choose_action

        args, receipt = choose_action(self.codex, self.root, items, INSTRUCTIONS, TOOL, self.effort, timeout)
        self._log("codex-model-receipts.jsonl", {"episode": episode, "step": step, **receipt})
        return [{"type": "function_call", "name": TOOL["name"], "call_id": receipt["turn_id"],
                 "arguments": json.dumps(args)}]

    def _log(self, filename, row):
        with (self.root / filename).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def _action(self, args, timeout):
        if not isinstance(args, dict):
            raise ValueError("Tool arguments must be an object")
        op = args.get("op")
        if op not in {"observe", "project", "locate", "pick", "submit", "remember", "recall"}:
            raise ValueError("Choose a supported frame operation")
        feedback = self._feedback(args.get("feedback")) if op in {"pick", "submit"} else None
        if feedback and feedback["finding"] == "unclear":
            raise ValueError("Visual evidence is unclear. Reinspect the frame before executing motion")
        if op == "remember":
            note = args.get("note")
            if not isinstance(note, str) or not 0 < len(note.strip()) <= 1500:
                raise ValueError("Use a short episode-local memory note")
        if op in {"remember", "recall"}:
            return self._memory(args, timeout)
        encoded = {key: value if isinstance(value, str) else json.dumps(value, allow_nan=False)
                   for key, value in args.items() if key != "feedback"}
        if not self.opencc_cli:
            tools = ["FrameAction"]
            if op in {"locate", "project"}:
                tools.append("VisualGrounding")
            if feedback:
                tools.append("FeedbackGate")
            result = run_frame_action(encoded, root=self.work)
            return {"tools": tools, "result": result, "feedback": feedback}
        with opencc_session(self.opencc_cli, self.work, timeout) as call:
            tools = []
            if op in {"project", "locate"}:
                measured = measure_with_codeact(call, self.work, encoded)
                tools.append("CodeAct")
            run_id, result = native_action(call, encoded)
            tools.extend(["CodeRun", "Action"])
            if tools[0] == "CodeAct" and result != measured:
                raise RuntimeError("CodeAct and the reusable Action disagree")
            if feedback and "error" not in result:
                graph = json.loads((self.work / "submitted.json").read_text())
                validate_vauto(call, graph, feedback)
                tools.append("Vauto")
            return {"run_id": run_id, "tools": tools, "result": result, "feedback": feedback}

    def _feedback(self, value):
        if self.last_motion is None:
            return {"finding": "initial", "evidence": "First motion from the current RGB packet"}
        if not isinstance(value, dict) or value.get("finding") not in {"verified", "recover", "unclear"}:
            raise ValueError("Report the preceding motion outcome using feedback.finding and feedback.evidence")
        evidence = value.get("evidence")
        if not isinstance(evidence, str) or not 0 < len(evidence.strip()) <= 600:
            raise ValueError("Provide short visual evidence from the current frame")
        return {"finding": value["finding"], "evidence": evidence}

    def _memory(self, args, timeout):
        write = args["op"] == "remember"
        if not self.opencc_cli:
            if write:
                self.episode_note = args["note"]
            result = {"saved": len(self.episode_note)} if write else {"content": self.episode_note}
            return {"tools": ["EpisodeMemory"], "result": result}
        with opencc_session(self.opencc_cli, self.work, timeout) as call:
            if write:
                saved = call("MemoryTool", {"action": "temp_save", "content": args["note"]})
                result = {"saved": saved["length"]}
            else:
                read = call("MemoryTool", {"action": "temp_read"})
                result = {"content": read.get("content", "")}
            return {"tools": ["MemoryTool"], "result": result}

    def _compile(self, graph, obs):
        if graph["step"] != obs["step"]:
            raise ValueError("The tool backend returned a stale motion graph")
        nodes = graph["nodes"]
        max_steps = PICK_LIMIT if graph.get("operation") == "pick" else SEGMENT_LIMIT
        validate_nodes(nodes, max_steps)
        count = sum(node["steps"] for node in nodes)
        remaining = obs["remaining_steps"]
        if remaining is not None and count > remaining:
            raise ValueError(f"Motion requires {count} steps but only {remaining} remain")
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
        obs["total_steps"] = self.total_steps
        obs["remaining_steps"] = max(0, self.total_steps - step + 1) if self.total_steps is not None else None
        graph_path = self.work / "submitted.json"
        graph_path.unlink(missing_ok=True)
        snapshot = self.work / "obs"
        snapshot.mkdir(exist_ok=True)
        public = {key: obs[key] for key in (
            "episode", "step", "instruction", "state", "observed_ee_poses_xyz_wxyz",
            "initial_state", "last_motion", "total_steps", "remaining_steps"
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
        if self.last_motion is not None:
            memory = self._action({"op": "recall"}, min(15, timeout))
            public["memory"] = memory["result"]["content"]
            self._log("opencc-actions.jsonl", {
                "episode": episode, "step": step, "operation": "recall", "tools": memory["tools"]})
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
                    "operation": args["op"], "run_id": receipt.get("run_id"), "tools": receipt["tools"],
                    "feedback": receipt.get("feedback"),
                })
                answer = receipt["result"]
                if args["op"] in {"pick", "submit"} and not (isinstance(answer, dict) and "error" in answer):
                    graph = json.loads(graph_path.read_text())
                    chunk = self._compile(graph, public)
                    self.last_motion = {"step": step, "nodes": graph["nodes"], "controls": len(chunk["steps"])}
                    return chunk
            except (ValueError, KeyError, TypeError) as exc:
                answer = {"error": str(exc)}
            items.append({"type": "function_call_output", "call_id": call["call_id"], "output": json.dumps(answer)})
        raise RuntimeError("Astra did not supply a valid motion segment in eight tool rounds")
