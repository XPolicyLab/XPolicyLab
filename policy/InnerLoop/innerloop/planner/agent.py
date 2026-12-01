# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/harness/runner.py.
# Changes: the model is reached through codex (innerloop.planner.codex) instead of an HTTP API: one planning round
# is one codex turn (on the episode's conversation for up to `conversation_rounds` rounds, so that earlier images,
# calculations and tool results stay visible; then a fresh conversation starts from the memory and round
# summaries), and the tools (run_python, view_image, submit_trajectory, end_attempt) are
# served by an MCP server in this process (innerloop.planner.mcp_server); with motion from code on, a bridge
# forwards the workspace's robot.execute / robot.check to the episode while run_python runs; the round context is
# assembled here
# (the instruction and the official task description, memory, round summaries, current observation and images); the checkpoint
# reviewer is the local vision judge with a low-effort codex fallback; every round is recorded in rounds/NNN;
# every plan sent to the episode carries the scene the planner registered (workspace module scene); a turn ends
# the moment its submit_trajectory or end_attempt is accepted, so no further model request follows it.
"""The planner process of one episode: answers the episode's planning and checkpoint requests (file IPC)."""

from __future__ import annotations

import argparse
import json
import shutil
import signal
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from ..base.controller.scene_model import ARMS as SCENE_ARMS, SceneError, validate_scene
from ..base.io_utils import atomic, read_json
from ..base.protocol import PLAN_SCHEMA, ContractError, normalize_plan, obj, validate_decision
from ..base.records import round_dir
from ..base.termination import END_SCHEMA, TerminationRejected, validate_termination
from .checkpoint import judge_decision, parse_codex_decision
from .codex import DEFAULT_MODEL, CodexPlanner, ModelApi, RoundUsage
from .history import RoundHistory, fingerprint, memory_metrics
from .mcp_server import McpServer, Tool, image_block, text_block
from .observations import CAMERAS, model_json, model_observation, stage_observation
from .sandbox import MAX_VIEW_IMAGE_EDGE_PX, Sandbox

BASE = Path(__file__).resolve().parents[1] / "base"
ASSETS = BASE / "assets"
WORKSPACE_FILES = ("observation_io.py", "geom.py", "robot.py", "look.py", "scene.py", "geometry_reference.md",
                   "geometry_interfaces.md", "geometry_evidence.md")

TOOLS_SCHEMA = {
    "submit_trajectory": ("Submit pose targets and gripper commands for one action group, or two with an intermediate "
                          "visual checkpoint. Ends the round.", PLAN_SCHEMA),
    "run_python": ("Offline persistent Python with np, Image, obs, geom, look and scene preloaded. Use print() for values. "
                   "Save crops with obs.save_crop and list their paths in return_images to display them after a "
                   "successful run. No simulator or network access.",
                   obj({"code": {"type": "string", "description": "Executable Python source with real newlines."},
                        "return_images": {"type": "array", "items": {"type": "string"}, "maxItems": 4,
                                          "description": f"Optional workspace PNG/JPEG paths to display, long edge <= {MAX_VIEW_IMAGE_EDGE_PX} px."}},
                       required=["code"])),
    "view_image": ("Inspect up to four saved workspace images (camera images or crops).",
                   obj({"paths": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 4}},
                       required=["paths"])),
    "end_attempt": ("Abandon only an irrecoverable physical state with no feasible progress or recovery. Low budget is "
                    "not a stopping reason. Ends the round and the episode.", END_SCHEMA),
}
TOOLLESS_ROUNDS_LIMIT = 2
#: How long the planner waits for the episode's answer to a dry run. Dry runs come from code (robot.check); the
#: check_trajectory tool went in v1.2 (no call in v1.1's trial episodes, ~2k tokens of schema on every request).
#: Their answer files are numbered after the six that tool once had, so the episode side is unchanged.
CHECKS_PER_ROUND = 6
CHECK_WAIT_S = 45.0
#: Groups a round may execute from its code (robot.execute), and checks it may ask from code (robot.check).
EXECUTIONS_PER_ROUND = 24
CODE_CHECKS_PER_ROUND = 24
#: With motion from code a run_python call lasts as long as its motions: codex waits this long for a tool call,
#: and the workspace refuses to start a motion once the call has run this long.
CODE_MOTION_TOOL_TIMEOUT_S = 660
CODE_MOTION_CALL_LIMIT_S = 600.0
CODE_MOTION_TOOL_NOTE = (" With motion from code on: robot.execute(group) runs one action group now and returns its "
                         "result, robot.execute([g1, g2, ...]) runs a chain that stops at the first surprise; "
                         "robot.check(group) is the dry run.")
#: A conversation is continued while its last request used at most this share of the model's context window.
CONVERSATION_CONTEXT_SHARE = 0.6
CONTINUES = ("This round continues the conversation above. The instruction and the official task description are unchanged, and your "
             "earlier rounds of this conversation (images, calculations, tool results, submissions) remain visible: "
             "build on them and measure again only what may have changed. Images and geometry helpers now default to "
             "the new observation.")
RESTARTS = ("A fresh conversation starts here. Earlier rounds are no longer visible in full: rely on your memory, the "
            "summaries below and the Python workspace, which persists.")
GRIPPER_FIELDS = ("commanded_gap_mm", "measured_gap_mm", "fingers_at_command", "possession", "possession_basis")


def round_grippers(obs: dict) -> dict:
    """The round observation's gripper state per arm (commanded and wrist-image measured), for the record."""
    return {arm: {k: (obs.get("state", {}).get(arm) or {}).get(k) for k in GRIPPER_FIELDS} for arm in ("left", "right")}


NUDGE = ("No action was submitted, so nothing executed. End this round now with exactly one final tool call: "
         "submit_trajectory for motion or a stationary wait (active_arms none with a positive duration_s), or end_attempt "
         "only for an irrecoverable state.")
BOOTSTRAP = ("import numpy as np, scipy\nfrom PIL import Image\ntry:\n    import matplotlib\n    matplotlib.use('Agg')\n"
             "    import matplotlib.pyplot as plt\nexcept Exception:\n    plt = None\n"
             "import observation_io, geom as _geom_module, robot, look, scene\nobs, geom = observation_io, _geom_module\n"
             "observation_io.configure('observations/{oid}/manifest.json')\n"
             "geom.configure('observations/{oid}/observation.json')\n"
             "assert all(obs.image(c).shape[-1] == 3 for c in {cameras!r})\n"
             "print('OBSERVATION_READY')")


@dataclass
class RoundState:
    req: dict
    number: int
    folder: Path
    done: threading.Event = field(default_factory=threading.Event)
    python_calls: list = field(default_factory=list)
    views: list = field(default_factory=list)
    checks: list = field(default_factory=list)
    executions: list = field(default_factory=list)
    code_checks: int = 0
    final: dict | None = None
    raw_final: dict | None = None
    repairs: list = field(default_factory=list)
    rejections: list = field(default_factory=list)
    reply_written: bool = False


class RobotBridge:
    """Serves the workspace's robot requests (innerloop/base/workspace/robot.py) while one run_python call runs.

    The workspace writes ``robot/req_<n>.json`` with the call's token; each is forwarded to the episode by the
    agent and answered in ``robot/ans_<n>.json``. Requests left over from an earlier call are answered as stale and
    never executed. The time spent serving is added to the call's time limit."""

    def __init__(self, agent: "Agent", current: "RoundState"):
        self.agent, self.current = agent, current
        self.folder = agent.sandbox.work / "robot"
        self.token = uuid.uuid4().hex
        self.started = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="robot-bridge", daemon=True)

    def start(self):
        self.folder.mkdir(exist_ok=True)
        for stale in self.folder.glob("req_*.json"):
            answer = stale.with_name("ans_" + stale.name[4:])
            if not answer.exists():
                atomic(answer, {"ok": False, "outcome": "REJECTED", "reason": "stale request of an earlier run_python call"})
        atomic(self.folder / "call.json", {"token": self.token})
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=10)
        (self.folder / "call.json").unlink(missing_ok=True)

    def _run(self):
        while not self._stop.is_set():
            for query in sorted(self.folder.glob("req_*.json")):
                answer = query.with_name("ans_" + query.name[4:])
                if answer.exists():
                    continue
                request = read_json(query)
                if request is None:
                    continue
                started = time.monotonic()
                try:
                    if request.get("token") != self.token:
                        result = {"ok": False, "outcome": "REJECTED", "reason": "request of another run_python call"}
                    elif request.get("kind") == "execute" and time.monotonic() - self.started > CODE_MOTION_CALL_LIMIT_S:
                        result = {"ok": False, "outcome": "REJECTED", "reason": "this run_python call has run for "
                                  f"{CODE_MOTION_CALL_LIMIT_S / 60:.0f} minutes: no further motion from it; end the call "
                                  "and continue in a new one"}
                    else:
                        result = self.agent.serve_robot(self.current, request)
                except Exception as exc:  # noqa: BLE001 - the workspace gets the failure as a result
                    result = {"ok": False, "outcome": "REJECTED", "reason": f"{type(exc).__name__}: {exc}"[:400]}
                self.agent.sandbox.allowance_s += time.monotonic() - started
                atomic(answer, result)
            self._stop.wait(0.02)


#: Without a codex home the codex CLI would use the machine's default login (~/.codex). A stale copy of a login
#: there presents a refresh token that was already used, which can end that account's login on every machine.
NO_CODEX_HOME = ("no way to reach the model was given: the planner never uses this machine's default login. Set "
                 "api_base_url in deploy.yml (INNERLOOP_API_BASE_URL) and give the API key (INNERLOOP_API_KEY, or "
                 "api_key_file), or give a codex home with an account login (the dispatcher's homes, --codex-home of "
                 "innerloop.lab.episode, INNERLOOP_CODEX_HOME for the policy shell), or a codex_script "
                 "(INNERLOOP_CODEX_SCRIPT) for a run without model calls.")


class Agent:
    def __init__(self, root, config: dict):
        self.root = Path(root).resolve()
        self.config = dict(config)
        self.planner_dir = self.root / "planner"
        self.planner_dir.mkdir(parents=True, exist_ok=True)
        self.sandbox = Sandbox(self.root / "sandbox", self.config.get("sandbox_python") or sys.executable,
                               memory_limit_mib=int(self.config.get("sandbox_memory_mib") or 8192))
        #: A platform's own texts (platform_assets: a folder) replace the geometry context of the instructions and the
        #: workspace's reference files of the same name; RoboDojo's are used where it has none.
        self.platform_assets = Path(self.config["platform_assets"]) if self.config.get("platform_assets") else None
        for name in WORKSPACE_FILES:
            shutil.copy2(self._asset(BASE / "workspace" / name), self.sandbox.work / name)
        self.cameras = CAMERAS
        self.history = RoundHistory()
        self.usage_total = RoundUsage()
        self.usage_rounds: dict[str, dict] = {}
        self.checkpoint_usage = RoundUsage()
        self.round: RoundState | None = None
        self.lock = threading.Lock()
        #: Motion from code: the workspace's robot.execute / robot.check reach the episode during run_python.
        self.code_motion = bool(self.config.get("code_motion"))
        self._python_lock = threading.Lock()
        tools = [Tool(name, desc + (CODE_MOTION_TOOL_NOTE if self.code_motion and name == "run_python" else ""), schema,
                      getattr(self, "_tool_" + name)) for name, (desc, schema) in TOOLS_SCHEMA.items()]
        self.events = (self.planner_dir / "mcp_events.jsonl").open("a", buffering=1)
        self.mcp = McpServer(tools, log=lambda e: self.events.write(json.dumps({"t": time.time(), **e}) + "\n"))
        self.codex = None
        self._instructions = None
        self.toolless_rounds = 0  # consecutive rounds in which the model called no tool at all
        #: Rounds per conversation: 1 gives every round a fresh conversation that sees round summaries only.
        self.conversation_rounds = max(1, int(self.config.get("conversation_rounds") or 1))
        self.conversation_share = float(self.config.get("conversation_context_share") or CONVERSATION_CONTEXT_SHARE)
        self.conversation = {"index": 0, "rounds": 0, "context_tokens": 0, "context_window": 0, "open": False}

    def _asset(self, default: Path) -> Path:
        """The platform's file of this name when it has one (platform_assets), else the default."""
        if self.platform_assets is not None and (self.platform_assets / default.name).is_file():
            return self.platform_assets / default.name
        return default

    # -- the task plan and the registered scene ---------------------------------------------------------------
    def _scene_file(self) -> Path:
        return self.sandbox.work / "scene" / "scene.json"

    def registered_scene(self) -> dict:
        """The scene as the workspace's scene module holds it, checked (SceneError when it is malformed)."""
        data = read_json(self._scene_file(), None)
        return validate_scene(data if isinstance(data, dict) else None)

    def _with_scene(self, plan: dict) -> dict:
        """The plan as it goes to the episode: with the registered scene attached."""
        scene = self.registered_scene()
        if scene["obstacles"] or any(scene["held"].values()):
            plan = dict(plan, scene=scene)
        return plan

    # -- context -------------------------------------------------------------------------------------------
    def instructions(self) -> str:
        if self._instructions is None:
            text = (ASSETS / "prompt.md").read_text()
            if self.code_motion:
                text += "\n" + (ASSETS / "prompt_code_motion.md").read_text()
            text += "\n" + self._asset(ASSETS / "geometry_context.md").read_text()
            if self.sandbox.runtime:
                text += "\nActual Python environment: " + json.dumps(self.sandbox.runtime, separators=(",", ":")) + "\n"
            self._instructions = text
            atomic(self.planner_dir / "instructions.json", {"text": text, "sha256": fingerprint(text)})
        return self._instructions

    def continues_conversation(self) -> bool:
        """Whether the next round is added to the open conversation (else a fresh one starts)."""
        c = self.conversation
        if self.conversation_rounds <= 1 or not c["open"] or c["rounds"] >= self.conversation_rounds:
            return False
        if c["context_window"] and c["context_tokens"] > self.conversation_share * c["context_window"]:
            return False
        return True

    def round_context(self, req: dict, obs: dict, shown: list, continuing: bool = False) -> str:
        visible = model_observation(obs, req["observation_id"])
        seconds = max(0, int(req["deadline"] - time.time() - 1))
        lines = [f"# Planning round {req['round']} (observation {req['observation_id']})", ""]
        if continuing:
            lines += [CONTINUES, ""]
        else:
            if self.conversation_rounds > 1 and req["round"] > 1:
                lines += [RESTARTS, ""]
            lines += ["## Instruction", str(obs.get("instruction", "")), "", "## Official task description", str(obs.get("task_description", "")), ""]
            memory = self.history.latest_memory
            lines += ["## Your memory", memory["text"] if memory else "(none yet: this is the first submission)", ""]
            summaries = self.history.summaries(shown)
            lines += ["## Earlier rounds", model_json(summaries) if summaries else "(none)", ""]
        lines += ["## Current observation", model_json(visible), "",
                  f"{seconds} wall seconds remain in this planning window; {obs.get('planning_rounds_remaining')} "
                  f"planning rounds and {obs.get('control_steps_remaining')} control steps remain in the episode.",
                  self._images_line()]
        return "\n".join(lines)

    def _images_line(self) -> str:
        if tuple(self.cameras) == CAMERAS:
            return "The three current camera images follow (head, left wrist, right wrist)."
        return f"The {len(self.cameras)} current camera images follow ({', '.join(self.cameras)})."


    # -- tools ----------------------------------------------------------------------------------------------
    def _active(self) -> RoundState | None:
        current = self.round
        if current is None or current.done.is_set() or current.req.get("kind") != "plan":
            return None
        return current

    def _closed(self):
        return [text_block("No planning round is open (its final tool was already accepted or its window ended). "
                           "Call no further tools; end your turn.")], True

    def _tool_run_python(self, arguments: dict):
        current = self._active()
        if current is None:
            return self._closed()
        if set(arguments) - {"code", "return_images"} or not isinstance(arguments.get("code"), str):
            return [text_block("run_python takes code (a Python source string) and optional return_images.")], True
        paths = arguments.get("return_images") or []
        if not isinstance(paths, list) or len(paths) > 4 or any(not isinstance(p, str) for p in paths):
            return [text_block("return_images must be a list of at most four workspace paths.")], True
        if not self._python_lock.acquire(blocking=False):
            # A call that executes motion can outlast the tool timeout; a second call must not run beside it.
            return [text_block("The previous run_python call is still running (it may be executing motion). Nothing was "
                               "run. Wait for its result, or end the round with submit_trajectory once it has ended.")], True
        try:
            index = len(current.python_calls) + 1
            log = current.folder / "python" / f"{index:02d}"
            started = time.monotonic()
            bridge = RobotBridge(self, current).start() if self.code_motion else None
            try:
                result = self.sandbox.execute(arguments["code"], log, current.req["deadline"] - 2)
            finally:
                if bridge is not None:
                    bridge.stop()
        finally:
            self._python_lock.release()
        meta = read_json(log / "meta.json", {}) or {}
        failed = meta.get("returncode") != 0
        current.python_calls.append({"index": index, "seconds": round(time.monotonic() - started, 3),
                                     "returncode": meta.get("returncode"), "code": f"python/{index:02d}/code.py",
                                     "output": f"python/{index:02d}/output.txt", "return_images": paths})
        blocks = [text_block(result)]
        if paths and not failed:
            for value in paths:
                try:
                    blocks.append(image_block(self.sandbox.image_path(value)))
                    current.views.append({"tool": "run_python", "path": value})
                except Exception as exc:  # noqa: BLE001
                    failed = True
                    blocks.append(text_block(f"Image {value}: {type(exc).__name__}: {exc}. Python already ran; display the "
                                             "saved file without repeating the calculation."))
        return blocks, failed

    def _tool_view_image(self, arguments: dict):
        current = self._active()
        if current is None:
            return self._closed()
        paths = arguments.get("paths")
        if isinstance(arguments.get("path"), str) and not paths:
            paths = [arguments["path"]]
        if not isinstance(paths, list) or not 1 <= len(paths) <= 4:
            return [text_block("view_image takes paths: a list of one to four workspace image paths.")], True
        blocks, failed = [], False
        for value in paths:
            try:
                blocks += [text_block(f"Image {value}:"), image_block(self.sandbox.image_path(value))]
                current.views.append({"tool": "view_image", "path": value})
            except Exception as exc:  # noqa: BLE001
                failed = True
                blocks.append(text_block(f"Image {value}: {type(exc).__name__}: {exc}"))
        return blocks, failed

    def _reply(self, current: RoundState, payload: dict) -> bool:
        """Write the episode's reply unless the request expired or was superseded."""
        req = current.req
        latest = read_json(self.root / "READY.json", {}) or {}
        if (time.time() >= req["deadline"] - 0.5 or (self.root / "END.json").exists()
                or latest.get("request_id") != req["request_id"]):
            return False
        atomic(self.root / "observations" / req["observation_id"] / "reply.json",
               {k: req[k] for k in ("run_id", "request_id", "observation_id")} | {"payload": payload})
        current.reply_written = True
        return True

    def _ask_episode(self, current: RoundState, name: str, plan: dict, wait_s: float | None):
        """Put a question to the episode in the open request's folder and wait for its answer (None: no answer
        before ``wait_s``, the round's deadline or the episode's end)."""
        folder = self.root / "observations" / current.req["observation_id"]
        answer = folder / f"{name}.answer.json"
        atomic(folder / f"{name}.json", plan)
        limit = current.req["deadline"] - 3
        if wait_s is not None:
            limit = min(limit, time.time() + wait_s)
        while time.time() < limit and not (self.root / "END.json").exists():
            result = read_json(answer)
            if result is not None:
                return result
            time.sleep(0.02)
        return read_json(answer)

    def serve_robot(self, current: RoundState, request: dict) -> dict:
        """One request of the workspace's robot module: a dry run or the execution of one group."""
        kind = request.get("kind")
        try:
            plan, _ = normalize_plan({"groups": request.get("groups")})
        except (ContractError, ValueError, TypeError, KeyError) as exc:
            return {"ok": False, "outcome": "REJECTED", "reason": "invalid group: " + str(exc)[:400]}
        plan.pop("memory", None)
        try:
            plan = self._with_scene(plan)
        except SceneError as exc:
            return {"ok": False, "outcome": "REJECTED", "reason": "the registered scene is malformed: " + str(exc)[:300]}
        if kind == "check":
            if current.code_checks >= CODE_CHECKS_PER_ROUND:
                return {"ok": False, "reason": f"no more checks from code in this round ({CODE_CHECKS_PER_ROUND} used)"}
            current.code_checks += 1
            # Checks from code are numbered after the tool's own, in the same answer scheme of the episode.
            result = self._ask_episode(current, f"check_{CHECKS_PER_ROUND + current.code_checks:02d}", plan, CHECK_WAIT_S)
            return result if result is not None else {"ok": False, "reason": "the check was not answered in time"}
        if kind != "execute":
            return {"ok": False, "outcome": "REJECTED", "reason": f"unknown robot request {kind!r}"}
        if len(plan["groups"]) != 1:
            return {"ok": False, "outcome": "REJECTED", "reason": "robot.execute takes one action group at a time"}
        if len(current.executions) >= EXECUTIONS_PER_ROUND:
            return {"ok": False, "outcome": "REJECTED",
                    "reason": f"no more executions from code in this round ({EXECUTIONS_PER_ROUND} used); end the round"}
        index = len(current.executions) + 1
        entry = {"index": index, "ok": None, "outcome": None, "reason": None, "observation_id": None}
        current.executions.append(entry)
        result = self._ask_episode(current, f"exec_{index:02d}", plan, None)
        if result is None:
            entry["reason"] = "not answered before the round's deadline"
            return {"ok": False, "outcome": "UNKNOWN", "reason": "the execution was not answered before the round's "
                    "deadline; the group may have run: look at the next observation"}
        new = result.get("observation_id")
        if new:
            stage_observation(self.root, self.sandbox.work, {"run_id": current.req["run_id"], "request_id": current.req["request_id"],
                                                             "observation_id": new, "kind": "snapshot"})
        entry.update(ok=bool(result.get("ok")), outcome=result.get("outcome"), reason=result.get("reason"), observation_id=new,
                     control_steps_used=result.get("control_steps_used"))
        return result

    def _tool_submit_trajectory(self, arguments: dict):
        current = self._active()
        if current is None:
            return self._closed()
        try:
            plan, repairs = normalize_plan(arguments)
        except (ContractError, ValueError, TypeError, KeyError) as exc:
            current.rejections.append({"tool": "submit_trajectory", "error": str(exc)[:1000], "raw": arguments})
            return [text_block("No motion submitted. " + str(exc) + " Fix only the named fields; unused null fields may be omitted.")], True
        try:
            plan = self._with_scene(plan)
        except SceneError as exc:
            current.rejections.append({"tool": "submit_trajectory", "error": "malformed scene: " + str(exc)[:300]})
            return [text_block("No motion submitted: the registered scene is malformed: " + str(exc))], True
        current.raw_final, current.repairs = arguments, repairs
        self.history.accept_memory(plan.get("memory"), current.req["observation_id"])
        if not self._reply(current, plan):
            current.done.set()
            return [text_block("The planning window ended before this submission; nothing will execute. End your turn.")], True
        current.final = {"tool": "submit_trajectory", "plan": plan}
        current.done.set()
        self._end_turn()
        note = ("Trajectory accepted for execution; this confirms protocol validity only. The next round's observation "
                "will report what happened. The round is over.")
        return [text_block(note)], False

    def _tool_end_attempt(self, arguments: dict):
        current = self._active()
        if current is None:
            return self._closed()
        try:
            validate_termination(arguments, {})
        except TerminationRejected as exc:
            current.rejections.append({"tool": "end_attempt", "error": str(exc)})
            return [text_block("Termination rejected: " + str(exc))], True
        except (ValueError, TypeError, KeyError) as exc:
            current.rejections.append({"tool": "end_attempt", "error": str(exc)})
            return [text_block("No termination: " + str(exc))], True
        current.raw_final = arguments
        if not self._reply(current, {"tool": "end_attempt", **arguments}):
            current.done.set()
            return [text_block("The planning window ended before this request. End your turn.")], True
        current.final = {"tool": "end_attempt", "value": arguments}
        current.done.set()
        self._end_turn()
        return [text_block("Termination accepted; the official environment result remains authoritative. End your turn.")], False

    def _end_turn(self):
        """The round's final tool call is accepted: end the codex turn before answering it, so that no further model
        request (in v1.1 a closing line, ten requests an episode) is made for this round."""
        end = getattr(self.codex, "end_turn_now", None)
        if end is not None:
            try:
                end()
            except Exception:  # noqa: BLE001 - the provider's watchdog still ends the turn after its grace period
                pass

    # -- requests -------------------------------------------------------------------------------------------
    def _cameras(self, manifest: dict) -> tuple:
        """The cameras of a published observation (the platform's; RoboDojo's three when the manifest names none)."""
        return tuple((manifest or {}).get("cameras") or CAMERAS)

    def _configure(self, req: dict):
        _, manifest, _ = stage_observation(self.root, self.sandbox.work, req)
        self.cameras = self._cameras(manifest)
        configured = self.sandbox.configure(BOOTSTRAP.format(oid=req["observation_id"], cameras=self.cameras),
                                            self.planner_dir / "configure" / req["observation_id"], req["deadline"] - 2,
                                            req["observation_id"])
        status = json.loads(configured.split("\n", 1)[0])
        if status.get("returncode") != 0 or "OBSERVATION_READY" not in configured:
            raise RuntimeError("observation_workspace_error: " + configured[-800:])
        return read_json(self.sandbox.work / "observations" / req["observation_id"] / "observation.json")

    def _plan(self, req: dict) -> dict:
        budget = int(self.config.get("max_input_tokens") or 0)
        if budget and self.usage_total.input >= budget:
            # DESIGN section 3: planning rounds, wall clock and tokens are capped; this one is the token cap.
            return {"tool": "harness_stop", "reason": "planner_token_budget"}
        obs = self._configure(req)
        self.history.attach_execution(obs.get("last_execution"), obs.get("state_notice"))
        shown = self.history.begin_round(req["observation_id"])
        folder = round_dir(self.root, req["round"])
        folder.mkdir(parents=True, exist_ok=True)
        continuing = self.continues_conversation()
        thread = "ephemeral" if self.conversation_rounds <= 1 else ("continue" if continuing else "new")
        text = self.round_context(req, obs, shown, continuing)
        (folder / "context.md").write_text(text)
        parts = [text]
        for camera in self.cameras:
            parts += [f"CURRENT {req['observation_id']} {camera}",
                      {"image": str(self.sandbox.work / "observations" / req["observation_id"] / f"{camera}.jpg")}]
        current = RoundState(req=req, number=req["round"], folder=folder)
        with self.lock:
            self.round = current
        retries = max(0, int(self.config.get("max_turn_retries") or 0))
        result = self.codex.run_round(instructions=self.instructions(), parts=parts, deadline=req["deadline"] - 3,
                                      done=current.done, log_path=folder / "codex_events.jsonl",
                                      followups=[[NUDGE]] * retries, should_stop=self._episode_over, thread=thread)
        with self.lock:
            current.done.set()
            self.round = None
        conversation = None
        if thread != "ephemeral":
            c = self.conversation
            if not continuing:
                c.update(index=c["index"] + 1, rounds=0)
            c["rounds"] += 1
            c["context_tokens"] = int(getattr(result, "context_tokens", 0) or 0) or c["context_tokens"]
            c["context_window"] = int(getattr(result, "context_window", 0) or 0) or c["context_window"]
            c["open"] = not (result.status == "failed" or result.error_kind
                             or (result.interrupted or "").startswith("planner network lost"))
            conversation = {"index": c["index"], "round": c["rounds"], "continued": continuing,
                            "context_tokens": c["context_tokens"], "context_window": c["context_window"]}
        self.usage_total.add(result.usage)
        self.usage_rounds[str(req["round"])] = result.usage.as_dict()
        self._write_usage()
        final = current.final
        status = "submitted" if final and final["tool"] == "submit_trajectory" else ("ended" if final else "no_submission")
        self.history.close_round(submitted=(final or {}).get("plan") or ((final or {}).get("value") and {"end_attempt": final["value"]}),
                                 final_message=result.final_message, python_calls=len(current.python_calls), status=status)
        record = {"round": req["round"], "observation_id": req["observation_id"], "request_id": req["request_id"],
                  "sim_time_s": obs.get("sim_time_s"), "control_steps_used": obs.get("control_steps_used"),
                  "grippers": round_grippers(obs),
                  "images": [f"observations/{req['observation_id']}/{c}.jpg" for c in self.cameras],
                  "shown_rounds": shown, "conversation": conversation,
                  "python_calls": current.python_calls, "views": current.views, "checks": current.checks,
                  "executions": current.executions, "code_checks": current.code_checks,
                  "submitted_raw": current.raw_final if final else None,
                  "submitted": (final or {}).get("plan") if final and final["tool"] == "submit_trajectory" else None,
                  "end_attempt": (final or {}).get("value") if final and final["tool"] == "end_attempt" else None,
                  "repairs": current.repairs, "rejected_calls": current.rejections,
                  "memory": (self.history.latest_memory or {}).get("text"),
                  "memory_metrics": memory_metrics((self.history.latest_memory or {}).get("text") or ""),
                  "tokens": result.usage.as_dict(), "codex": {"status": result.status, "interrupted": result.interrupted,
                                                              "error": result.error, "error_kind": result.error_kind,
                                                              "tool_calls": result.tool_calls, "seconds": result.seconds,
                                                              "provider_waits": getattr(result, "provider_waits", 0),
                                                              "provider_wait_s": getattr(result, "provider_wait_s", 0.0)},
                  "final_message": result.final_message, "status": status, "reply_written": current.reply_written}
        atomic(folder / "round.json", record)
        self.toolless_rounds = self.toolless_rounds + 1 if not result.tool_calls else 0
        if final:
            return None  # the reply was written by the tool
        if self.toolless_rounds >= TOOLLESS_ROUNDS_LIMIT:
            # A model that calls no tool round after round cannot act (e.g. codex's tool host is off): stop early.
            return {"tool": "harness_stop", "reason": "planner_tools_unavailable"}
        if result.error_kind == "usageLimitExceeded":
            return {"tool": "harness_stop", "reason": "planner_usage_limit"}
        if result.interrupted and result.interrupted.startswith("planner network lost"):
            return {"tool": "harness_stop", "reason": "planner_network_lost"}
        if result.status == "failed" and result.error and not result.usage.input:
            return {"tool": "harness_stop", "reason": "planner_error: " + result.error[:200]}
        return {"tool": "harness_replan", "reason": "no_submission"}

    def _review(self, req: dict) -> dict:
        folder = round_dir(self.root, req["round"])
        folder.mkdir(parents=True, exist_ok=True)
        _, manifest, _ = stage_observation(self.root, self.sandbox.work, req)
        cameras = self._cameras(manifest)
        images = [self.sandbox.work / "observations" / req["observation_id"] / f"{c}.jpg" for c in cameras]
        reviewer = str(self.config.get("checkpoint_reviewer") or "judge")
        detail = {"observation_id": req["observation_id"], "expectation": req.get("expectation"),
                  "group_index": req.get("plan_group_index")}
        verdict = None
        if reviewer == "judge" and self.config.get("judge_url"):
            try:
                verdict, info = judge_decision(str(self.config["judge_url"]), images, str(req.get("expectation") or ""),
                                               req.get("remaining_groups") or [])
                detail.update(info)
            except Exception as exc:  # noqa: BLE001
                detail["judge_error"] = f"{type(exc).__name__}: {exc}"[:300]
        if verdict is None:
            prompt = (ASSETS / "checkpoint_prompt.md").read_text()
            prompt += ("\nAnswer with one line of JSON only: {\"decision\": \"CONTINUE\" or \"REPLAN\", \"reason\": \"...\"}. "
                       "Do not call any tool.")
            parts = [model_json({"expectation": req.get("expectation"), "completed_group": req.get("completed_group"),
                                 "remaining_groups": req.get("remaining_groups")})]
            for camera, path in zip(cameras, images):
                parts += [f"CURRENT {req['observation_id']} {camera}", {"image": str(path)}]
            result = self.codex.ask(instructions=prompt, parts=parts, deadline=req["deadline"] - 2,
                                    effort=str(self.config.get("checkpoint_effort") or "low"),
                                    log_path=folder / f"checkpoint_{req['observation_id']}.jsonl",
                                    should_stop=self._episode_over)
            self.checkpoint_usage.add(result.usage)
            self.usage_total.add(result.usage)
            self._write_usage()
            verdict = parse_codex_decision(result.final_message or "")
            detail.update(reviewer="codex", reply=result.final_message[:500], tokens=result.usage.as_dict())
        verdict = validate_decision(verdict)
        atomic(folder / f"checkpoint_{req['observation_id']}.json", {**detail, "verdict": verdict})
        return verdict

    def _episode_over(self) -> str | None:
        """Why a running turn should stop now: the episode ended or was stopped."""
        if (self.root / "END.json").exists():
            return "episode_ended"
        if (self.root / "STOP").exists():
            return "episode_stopped"
        return None

    def _write_usage(self):
        atomic(self.planner_dir / "usage.json", {"total": self.usage_total.as_dict(), "rounds": self.usage_rounds,
                                                 "checkpoint_codex": self.checkpoint_usage.as_dict(),
                                                 "model": self.config.get("model"), "effort": self.config.get("reasoning_effort"),
                                                 "api_model": self.config.get("api_model") if ModelApi.from_config(self.config) else None})

    def respond(self, req: dict) -> dict | None:
        if req["kind"] == "checkpoint":
            return self._review(req)
        return self._plan(req)

    # -- main loop ------------------------------------------------------------------------------------------
    def run(self):
        seen = set()
        try:
            result = self.sandbox.execute("import numpy, scipy, PIL\nprint('SANDBOX_READY')", self.planner_dir / "sandbox_preflight",
                                          time.time() + 120)
            if "SANDBOX_READY" not in result:
                raise RuntimeError("Python workspace preflight failed: " + result[-500:])
            self.mcp.start()
            if self.config.get("codex_script"):  # a scripted stand-in: no model call (simulator checks)
                from .scripted import ScriptedCodex

                self.codex = ScriptedCodex.from_file(self.mcp.url, self.config["codex_script"])
            else:
                # An API endpoint with a key, when one is set; otherwise an account login in a codex home.
                api = ModelApi.from_config(self.config)
                if api is None and not self.config.get("codex_home"):
                    raise RuntimeError(NO_CODEX_HOME)
                self.codex = CodexPlanner(mcp_url=self.mcp.url, workdir=self.sandbox.work, log_dir=self.planner_dir,
                                          model=str(self.config.get("model") or DEFAULT_MODEL),
                                          effort=str(self.config.get("reasoning_effort") or "high"),
                                          codex_home=None if api is not None else self.config.get("codex_home"),
                                          codex_bin=self.config.get("codex_bin"), api=api,
                                          tool_timeout_s=CODE_MOTION_TOOL_TIMEOUT_S if self.code_motion else 180).start()
            atomic(self.planner_dir / "ready.json", {"mcp_url": self.mcp.url, "time": time.time(),
                                                     "sandbox_network": self.sandbox.runtime.get("network")})
            while not (self.root / "END.json").exists():
                if (self.root / "STOP").exists():
                    return
                req = read_json(self.root / "READY.json")
                if not req or req["request_id"] in seen:
                    time.sleep(0.2)
                    continue
                seen.add(req["request_id"])
                if time.time() >= req["deadline"] - 1:
                    continue
                try:
                    payload = self.respond(req)
                except Exception as exc:  # noqa: BLE001
                    atomic(self.planner_dir / "errors" / f"{req['observation_id']}.json",
                           {"request": req, "error": repr(exc), "traceback": traceback.format_exc()})
                    if req["kind"] == "checkpoint":
                        payload = {"decision": "REPLAN", "reason": ("checkpoint unavailable: " + str(exc))[:300]}
                    elif "observation_workspace_error" in str(exc):
                        payload = {"tool": "harness_stop", "reason": "observation_workspace_error"}
                    else:
                        payload = {"tool": "harness_replan", "reason": ("planning error: " + str(exc))[:300]}
                if payload is None:
                    continue
                latest = read_json(self.root / "READY.json", {}) or {}
                if (time.time() < req["deadline"] and not (self.root / "END.json").exists()
                        and latest.get("request_id") == req["request_id"]):
                    atomic(self.root / "observations" / req["observation_id"] / "reply.json",
                           {k: req[k] for k in ("run_id", "request_id", "observation_id")} | {"payload": payload})
        finally:
            if self.codex is not None:
                self.codex.close()
            self.mcp.stop()
            self.sandbox.close()
            self._write_usage()
            self.events.close()


def main(argv=None):
    def interrupted(_signum, _frame):
        raise SystemExit("planner termination requested")

    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    Agent(args.episode_dir, json.loads(Path(args.config).read_text())).run()


if __name__ == "__main__":
    main()
