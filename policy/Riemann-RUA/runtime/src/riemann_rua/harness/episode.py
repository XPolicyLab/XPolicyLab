"""Episode harness: environment lifecycle, public evidence and task evaluation.

Composes AgentLoop and PythonRuntime with durable episode records, public
observation boundaries, and bounded wall-time/turn enforcement (Apache-2.0).
"""
from typing import Any
import json
from pathlib import Path
import time
import traceback
from dataclasses import fields
from riemann_rua.harness import prompts as cards
from riemann_rua.core.agent.conversation import Conversation, ToolResult
from riemann_rua.harness.records import Records
from riemann_rua.core.models.protocol import GatewayError
from riemann_rua.core.runtime.kernel import Stop
from riemann_rua.core.agent.loop import AgentLoop, LoopLimits, TOOLS
from riemann_rua.core.models.client import ModelClient
from riemann_rua.core.runtime import PythonRuntime
from riemann_rua.harness.config import HarnessSettings
from riemann_rua.harness.stagnation import StagnationTracker

TOOL_TEXT_MAX = 16_000
PICTURES_PER_TURN = 8


def _budget_floor(seconds: int) -> int:
    """Conservative prompt-only hint; input is exact remaining whole seconds."""
    quantum = 30 if seconds >= 120 else 10 if seconds >= 30 else 1
    return seconds // quantum * quantum


class HarnessEpisode:
    """One task lifecycle, using the same AgentLoop and PythonRuntime on every adapter."""
    def __init__(self, session, settings, result_dir, *, model_config=None, model_factory=ModelClient):
        self.session, self.s, self.info = session, settings, session.info
        self.model_config = dict(model_config or {})
        self.compact_progress_history = self.model_config.get(
            "compact_progress_history",
            "compact_progress_history" in self.model_config or settings.api == "openai",
        )
        if type(self.compact_progress_history) is not bool:
            raise ValueError("compact_progress_history must be a boolean")
        if self.compact_progress_history and settings.api != "openai":
            raise ValueError("compact_progress_history requires an OpenAI-compatible model API")
        self.proactive_recent_turns = self.model_config.get("proactive_recent_turns", 0)
        if type(self.proactive_recent_turns) is not int or self.proactive_recent_turns < 0:
            raise ValueError("proactive_recent_turns must be a nonnegative integer")
        if self.proactive_recent_turns and (settings.api != "openai" or settings.stream or settings.script):
            raise ValueError("proactive_recent_turns requires a nonstreaming OpenAI-compatible model API")
        self.model_factory = model_factory
        self.rec = Records(Path(result_dir), self.info, name=session.record_name())
        self.t0 = self.t_agent = time.monotonic()
        self.deadline = self.t0 + settings.budget_s
        self.open_s = None
        self.tools = []
        self.conv = self.gateway = self.kernel = None
        self.turn_pictures = []
        self.turns = self.cells = 0
        self.tokens = dict.fromkeys(('prompt','completion','cached','reasoning'),0)
        self.robot_calls = {}
        self.end, self.finish = 'unknown', None
        self.errors, self.cleanup_errors = [], []
        self.used = {}
        self._stagnation = StagnationTracker() if settings.stagnation_mode != "off" else None
        self._stagnation_stop = False

    def run(self):
        try:
            self._setup()
            self._loop()
        except Exception as error:
            self.end = 'error'
            self.errors.append(f'{type(error).__name__}: {error}')
            self.rec.event({'kind':'error','traceback':traceback.format_exc()})
        finally:
            self._wrap_up()

    def _setup(self):
        session, s = self.session, self.s
        session.open(s, self.rec, self._attach)
        self.t_agent = time.monotonic()
        self.open_s = round(self.t_agent-self.t0,1)
        self.deadline = self.t_agent+s.budget_s
        self.tools = session.tools()
        self.conv = Conversation(cards.system_prompt(session.prompt_folder(), variant=session.prompt_variant()),
            images_max=s.images_max, images_low=s.images_low, bytes_max=s.images_bytes_max, quality=s.jpeg_quality,
            compact_progress_history=self.compact_progress_history)
        if s.script:
            raise ValueError("Scripted execution mode is disabled on this RoboDojo eval-only branch.")
        else:
            from riemann_rua.core.models.provider import create_model
            effective_cfg = dict(self.model_config)
            if self.model_factory is ModelClient and s.model not in ("fixture", "mock"):
                effective_cfg.setdefault("context_reprojection_retries", 1)
            self.gateway = create_model(s,self.rec.dir,effective_cfg,model_factory=self.model_factory,log=self.rec.event)
            if self.proactive_recent_turns:
                if not isinstance(self.gateway, ModelClient):
                    raise ValueError("proactive_recent_turns requires the Riemann-RUA ModelClient")
                self.gateway.context.cell_receipts = self.conv.cell_receipts
        self.kernel = PythonRuntime(self.rec.workspace,self._dispatch_before_deadline,cpu_s=s.cell_cpu_s,
            idle_s=s.cell_idle_s,total_s=s.cell_total_s,proxy=session.proxy,log=self.rec.event)
        self.kernel.start()
        text,self.used = session.card(s)
        self.used["segmentation_available"] = bool(session.perception)
        adapt = getattr(session,'adapt_system_prompt',None)
        if adapt is not None:
            self.conv.messages[0]['content'] = adapt(self.conv.messages[0]['content'])
        text += (f'\nYou have up to {s.max_turns} replies and {s.budget_s / 60:.0f} minutes for this episode; '
                 f'{session.timing_note()}\n')
        pictures = [self._keep(self.conv.picture(image,f'{cam} at the start',pinned=True,kind=f'start_{cam}'))
                    for cam,image in session.start_pictures()]
        self.conv.user(text,pictures)
        self.rec.write_text('prompt.md',self.conv.messages[0]['content']+'\n\n'+text)
        self.rec.event({'kind':'start','settings':self._settings_record(),'card':self.used,'perception':session.perception})

    def _loop(self):
        self._loop_obj = loop = AgentLoop(self.conv,self.gateway,self.tools,self._answer,
            LoopLimits(self.s.max_turns,self.deadline,self.s.nudges,
                       self.s.history_reasoning and self.s.api=="openai"),
            stop_reason=self._stop_reason,
            finish_result=lambda:self.finish,nudge_text=self.session.nudge_text(),
            event=self._loop_event,before_turn=self._before_turn,
            after_turn=self._after_turn,model_error_types=(GatewayError,),
            recover_no_action=self._recover_no_action,
            request_observer=self.rec.request if self.model_config.get("record_actor_requests", False) else None)
        result = loop.run()
        self.end,self.turns,self.tokens = result.end,result.turns,result.usage
        self.errors.extend(result.errors)

    def _recover_no_action(self):
        base_msg = (
            "Output budget exhausted without a tool action. No action from that reply was executed. "
            "Do not repeat the same long reasoning. Review the current evidence and unresolved facts; "
            "choose one bounded diagnostic or one justified action and emit the python tool call directly. "
            "If neither is available, finish. This recovery shares the original turn/time budgets and is available once."
        )
        if getattr(self.s, "decision_state", False) and getattr(self.session, "decision", None) is not None:
            return base_msg + "\n" + json.dumps(self.session.decision.context(), ensure_ascii=False)
        return base_msg

    def _loop_event(self,kind,payload):
        if kind == "reply":
            self.turns = payload["turn"]
            self._last_reply_s = float(payload.get("seconds", 0.0) or 0.0)
            for key in self.tokens:
                self.tokens[key] += payload.get("usage", {}).get(key, 0)
        self.rec.event({"kind":kind,**payload})

    def _stop_reason(self):
        if self.session.over or (
            getattr(self.session, "step", None) is not None
            and getattr(self.session, "step_limit", None) is not None
            and self.session.step >= self.session.step_limit
        ):
            return "episode_over"
        if self._stagnation_stop:
            return "stagnation"
        return None

    def _before_turn(self):
        self.turn_pictures.clear()
        self._turn_moved = False
        self._turn_start_step = getattr(self.session, "step", None)
        if self._stagnation is not None:
            self._stagnation_before = (self.session.step, self._stagnation_state())
            self._stagnation_cells = []

    def _after_turn(self):
        cur_step = getattr(self.session, "step", None)
        step_lim = getattr(self.session, "step_limit", None)
        start_step = getattr(self, "_turn_start_step", None)
        if cur_step is not None and step_lim is not None and start_step is not None:
            if cur_step > start_step:
                self._zero_step_turns = 0
                self._step_active_llm_s = getattr(self, "_step_active_llm_s", 0.0) + getattr(self, "_last_reply_s", 0.0)
            elif not self.session.over and self.finish is None:
                self._zero_step_turns = getattr(self, "_zero_step_turns", 0) + 1
                if getattr(self.s, "stagnation_mode", "") == "enforce":
                    if self._zero_step_turns == 10:
                        self.conv.user(
                            f"Step progress check: 10 consecutive turns have executed 0 physical simulation steps "
                            f"(step remains {cur_step}/{step_lim}). Execute a physical robot action now or the "
                            f"episode will terminate for step stagnation."
                        )
                    elif self._zero_step_turns >= 15:
                        self._stagnation_stop = True
        if getattr(self, "gateway", None) is not None and getattr(self, "t_agent", None) is not None:
            lost = float(getattr(self.gateway, "lost_s", 0.0) or 0.0)
            active_llm_s = float(getattr(self, "_step_active_llm_s", 0.0) or 0.0)
            self.deadline = self.t_agent + self.s.budget_s + lost + active_llm_s
            if getattr(self, "_loop_obj", None) is not None:
                self._loop_obj.limits = LoopLimits(
                    self.s.max_turns, self.deadline, self.s.nudges,
                    self.s.history_reasoning and self.s.api == "openai"
                )
        pictures=self.turn_pictures[-PICTURES_PER_TURN:]
        if pictures:
            skipped=len(self.turn_pictures)-len(pictures)
            intro='Pictures from robot.look() in this turn (native resolution)'+(f' (the first {skipped} were left out: at most {PICTURES_PER_TURN} per turn)' if skipped else '')
            turn_lines = [intro + ':']
            host_obj = getattr(self.session, 'host', None)
            if host_obj is not None and hasattr(host_obj, '_state'):
                try:
                    turn_lines.append('[Proprioceptive State]\n' + str(host_obj._state()))
                except Exception:
                    pass
            self.conv.user('\n'.join(turn_lines),pictures)
        self.session.pictures_shown()
        if getattr(self, "_stagnation", None) is not None and self.finish is None and not self.session.over:
            self._observe_stagnation(pictures)

    def _stagnation_state(self):
        """Use cached public evidence without moving or rendering the robot."""
        snapshot = getattr(self.session, "public_snapshot", lambda: None)() or {}
        state = self._progress_state(getattr(self.session, "public_state", lambda: None)())
        frames = {name: frame.get("rgb_sha256") for name, frame in snapshot.get("frames", {}).items()}
        if state is None or not frames or not all(frames.values()):
            return None
        return json.dumps({"frame": state["frame"], "arms": state["arms"], "images": frames},
                          sort_keys=True, allow_nan=False)

    def _observe_stagnation(self, pictures):
        step_before, before_state = self._stagnation_before
        decision = self._stagnation.observe(
            turn=self.turns, seconds=self._agent_seconds(), step_before=step_before,
            step_after=self.session.step,
            images=[hashlib.sha256(picture.data).hexdigest() for picture in pictures],
            calls=[call for record in self._stagnation_cells for call in record["calls"]],
            outputs=[record["output"] for record in self._stagnation_cells],
            before_state=before_state, after_state=self._stagnation_state(),
        )
        if decision is None:
            return
        mode = self.s.stagnation_mode
        self.rec.event({"kind": "stagnation", "mode": mode, **decision})
        if mode != "enforce" or self.turns >= self.s.max_turns or time.monotonic() >= self.deadline:
            return
        if decision["decision"] == "warn":
            self.conv.user("Recent turns repeated the same public evidence without progress. "
                           "Use a distinct, evidence-supported recovery or a focused diagnostic "
                           "that could change the next action. If none is available, call finish.")
        else:
            self._stagnation_stop = True

    def _dispatch_before_deadline(self,name,args,kwargs):
        if time.monotonic()>=self.deadline:
            raise Stop('Actor wall-time limit reached; no further SDK call started')
        return self.session.dispatch(name,args,kwargs)

    def _attach(self,kind,image,caption):
        picture = self._keep(self.conv.picture(image,caption,kind=kind))
        for idx, existing in enumerate(self.turn_pictures):
            if existing.data == picture.data and existing.caption == caption:
                self.turn_pictures[idx] = picture
                return
        self.turn_pictures.append(picture)

    def _keep(self,picture):
        picture.file=self.rec.picture(picture.number,picture.kind,picture.data)
        return picture

    def _over_text(self):return self.session.over_text()
    def _agent_seconds(self):
        gateway = getattr(self, "gateway", None)
        lost = float(getattr(gateway, "lost_s", 0.0) or 0.0) if gateway is not None else 0.0
        return max(0.0, time.monotonic() - self.t_agent - lost)

    def _wrap_up(self):
        verdict=None
        conclude = self.session.conclude
        if self.end in {"error", "gateway_error", "unknown", "infrastructure_failure"}:
            conclude = getattr(self.session, "conclude_ungraded", conclude)
        try:verdict=conclude(60.)
        except Exception as error:self.errors.append(f'verdict: {error}')
        for name,closer in (('runtime',self.kernel),('model',self.gateway),('session',self.session)):
            if closer is None:continue
            try:closer.close()
            except Exception as error:
                self.cleanup_errors.append({'resource':name,'message':str(error)})
                self.errors.append(f'cleanup {name}: {error}')
        value=verdict or {}
        try:head=self.session.result_fields(value)
        except Exception as error:
            head={'task':self.info.get('task_name'),'seed':self.info.get('eval_seed')}
            self.errors.append(f'result fields: {error}')
        success_val = None if (self.session.bench == 'robodojo' and 'success' not in value) else bool(value.get('success'))
        result={**head,'bench':self.session.bench,'success':success_val,'progress':value.get('progress'),
            'step':value.get('step'),'step_limit':value.get('step_limit'),'verdict':value,'end':self.end,
            'finish':self.finish,'turns':self.turns,'cells':self.cells,'robot_calls':self.robot_calls,'tokens':self.tokens,
            'pictures':{'shown':len(self.conv.pictures) if self.conv else 0,'dropped':self.conv.dropped if self.conv else 0},
            'seconds':round(time.monotonic()-self.t0,1),'open_s':self.open_s,
            'settings':self._settings_record(),'card':self.used,'errors':self.session.errors+self.errors,
            'engine':'riemann_rua','cleanup_errors':self.cleanup_errors,
            **self.session.report(self.finish)}
        try:
            if self.conv is not None:self.rec.write_json('transcript.json',self.conv.for_record())
            self.rec.write_json('result.json',result)
        finally:self.rec.close()


    def _answer(self, call: dict[str, Any]) -> str | ToolResult:
        name = call["function"]["name"]
        if self.finish is not None:
            return "Not run: finish was called earlier in this reply."
        if self.session.over:
            return "Not run: " + self._over_text()
        try:
            args = json.loads(call["function"]["arguments"] or "{}")
            if not isinstance(args, dict):
                raise ValueError("the arguments are not a JSON object")
        except ValueError as exc:
            return f"Could not read the arguments of {name}: {exc}. Send them as a JSON object."
        if name == "python":
            code = args.get("code")
            if not isinstance(code, str) or not code.strip():
                return "python needs `code`: the Python source to run."
            return self._cell(code)
        if name == "finish":
            status = str(args.get("status") or "")
            self.finish = {"status": status, "summary": str(args.get("summary") or "")}
            self.rec.event({"kind": "finish", **self.finish})
            return self.session.finished_text()
        return f"There is no tool named {name!r}; use python or finish."

    def _execute_cell(self, code: str) -> tuple[str, dict[str, Any]]:
        self.cells += 1
        number = self.cells
        session = self.session
        before = session.step
        result = self.kernel.run(code)
        for c in result.calls:
            self.robot_calls[c["name"]] = self.robot_calls.get(c["name"], 0) + 1
        text = result.output
        if result.error:
            text = (text.rstrip("\n") + "\n" if text.strip() else "") + result.error
        text = _clip(text.strip("\n") or "(no output)")
        after = session.step
        moved = after is not None and before is not None and after != before
        step_lim = getattr(session, "step_limit", None)
        step_str = "" if after is None else (f"step {after} of {step_lim}" if step_lim is not None else f"step {after}")
        status = [step_str,
                  f"reply {self.turns} of {self.s.max_turns}"]
        if result.restarted:
            status.append("the Python session was restarted")
        text += "\n— " + " · ".join(x for x in status if x)
        if result.stopped or session.over:
            text += "\n" + self._over_text()
        record = {"output": result.output, "error": result.error, "stopped": result.stopped,
                  "restarted": result.restarted, "seconds": round(result.elapsed, 2),
                  "calls": result.calls, "step_before": before, "step_after": after,
                  "turn": self.turns}
        self.rec.cell(number, code, record)
        if self._stagnation is not None:
            self._stagnation_cells.append(record)
        if moved:
            self._turn_moved = True
            self.rec.frames(f"cell{number:03d}", session.frames())
        return text, record

    def _cell(self, code):
        # Both official adapters expose a copy of cached acknowledged state;
        # reading this adds no robot call, capture, or private evaluation.
        before = self._progress_state(getattr(self.session, "public_state", lambda: None)())
        text, record = self._execute_cell(code)
        if not hasattr(self.session, "record_public_event"):
            return text
        cell_id = f"cell-{self.cells:06d}"
        status = "error" if record["error"] else "ok"
        self.session.record_public_event("cell", {"cell_id": cell_id, "code": code,
            "stdout": record["output"], "exception": record["error"],
            "status": status,
            "step_before": record["step_before"], "step_after": record["step_after"],
            "source_sha256": hashlib.sha256(code.encode()).hexdigest()})
        receipt = None
        if self.proactive_recent_turns:
            receipt = {"cell_id": cell_id, "status": "stopped" if status == "ok" and record["stopped"] else status,
                "exception": record["error"], "step_before": record["step_before"], "step_after": record["step_after"],
                "calls": tuple(call["name"] for call in record["calls"])}
        feedback = self._progress_feedback(record, before)
        if feedback:
            feedback["text"] += self._memory_geometry_context()
            self.session.record_public_event("event", {"kind": "progress_feedback",
                "cell_id": cell_id, **feedback})
            return ToolResult(text, feedback["text"], receipt)
        if receipt is not None:
            return ToolResult(text, cell_receipt=receipt)
        return text

    def _memory_geometry_context(self):
        """Recall existing public estimates; never measure or infer an object pose."""
        memory = getattr(self.session, "memory", None)
        if memory is None:
            return ""
        world = memory.world()
        entities = [item for item in world["entities"].values()
                    if item["estimate"].get("kind") == "object_geometry"]
        entities.sort(key=lambda item: (item["fresh"], item["evidence_event_id"]), reverse=True)
        compact = []
        for item in entities[:4]:
            estimate, source = item["estimate"], item["estimate"].get("source", {})
            size = estimate.get("size_m")
            ratio = (round(size[2] / max(size[:2]), 3) if isinstance(size, (list, tuple)) and len(size) == 3
                     and all(type(value) in (int, float) and value > 0 for value in size) else None)
            compact.append({"entity_id": item["entity_id"],
                "status": "fresh_estimate" if item["fresh"] else "stale_last_seen_not_current_state",
                "geometry": {key: estimate[key] for key in ("label", "center_m", "size_m", "top_m",
                    "support_z_m", "grasp_yaw_deg", "uncertainty", "confidence") if key in estimate},
                "extent_ratio_z_over_max_xy": ratio,
                "source_camera_ids": source.get("camera_ids", []),
                "source_view_count": len(source.get("camera_ids", [])),
                "view_confidence": [{"camera_id": view.get("camera_id"), "confidence": view.get("confidence")}
                                    for view in estimate.get("outlines", [])],
                "coordinate_frame": source.get("coordinate_frame"),
                "source_state_version": item["last_seen_state_version"],
                "source_sim_time_s": item["last_seen_sim_time_s"],
                "source_snapshot_id": item["source_snapshot_id"],
                "source_physics_frame": item["last_seen_physics_frame"],
                "evidence_event_id": item["evidence_event_id"]})
        if not compact:
            return ""
        return ("\nRecent public geometry recalled from memory.world() (no new sensing): "
                "estimates, not simulator truth. Fresh means the same acknowledged state/physics; "
                "stale entries are historical and cannot establish a current grasp. Extent ratios are "
                "heuristics, not orientation labels; respect view confidence, occlusion and height warnings. "
                "A short 2-D projection alone does not invalidate fresh calibrated 3-D extents.\n" +
                json.dumps({"current_state_version": world["state_version"], "entities": compact},
                           sort_keys=True, allow_nan=False))

    @staticmethod
    def _progress_state(state):
        if not state:
            return None
        arms = {name: {key: arm[key] for key in ("pose", "opening_fraction",
                "applied_opening_fraction", "commanded_opening_fraction", "pose_reference",
                "pose_axes", "tcp_frame") if key in arm} for name, arm in state.get("arms", {}).items()}
        return {"state_version": state.get("state_version"),
                "counters": state.get("counters", {}),
                "frame": state.get("coordinate_frame", state.get("pose_frame")), "arms": arms}

    def _progress_feedback(self, record, before):
        """Budget reminder after preparation without ACKs; never execute a plan."""
        after = self._progress_state(self.session.public_state())
        if (record["stopped"] or self.session.over or not before or before != after
                or record["step_before"] is None or record["step_after"] != record["step_before"]):
            self._progress_cells = []
            return None
        window = getattr(self, "_progress_cells", [])
        window.append({"cell_id": f"cell-{self.cells:06d}", "calls": record["calls"]})
        self._progress_cells = window
        # Allow initial observation and planning. Changed code/results can still
        # consume the whole budget: remind at most once per three such cells.
        if len(window) < 3:
            return None
        self._progress_cells = []
        references = [item["cell_id"] for item in window]
        calls = [call for item in window for call in item["calls"]]
        reads = {"task", "state", "image", "depth", "look", "find", "measure", "to_world", "to_pixel", "camera", "things"}
        observations = sum(call["name"].split(".")[-1] in reads for call in calls)
        dry_runs = sum("dry_run=True" in call.get("args", "") for call in calls)
        step, limit = self.session.step, self.session.step_limit
        remaining = None if limit is None else max(0, limit - step)
        replies = max(0, self.s.max_turns - self.turns)
        seconds = max(0, int(min(self.s.budget_s - self._agent_seconds(), self.deadline - time.monotonic())))
        text = (f"Progress check: these 3 cells have no acknowledged execution steps or public robot-state change: "
                f"{', '.join(references)} ({observations} observation/read calls, {dry_runs} dry-run calls). "
                "Preparation can be useful; this is a budget reminder, not a task-failure verdict. " +
                (f"Execution step {step}/{limit}, {remaining} left; " if limit is not None else f"Execution step {step}; ") + f"replies {self.turns}/{self.s.max_turns}, "
                f"{replies} left; actor time at least {_budget_floor(seconds)}s left at this check.\n"
                "dry_run=True only checks a plan: it does not move the robot or make a tested waypoint "
                "the starting pose of another test. Use the actual current pose below. Before another "
                "observation, choose one feasible action supported by the evidence, or state one specific "
                "unresolved question and a bounded diagnostic that will change that action choice. "
                "Stop repeating read-only checks or dry_run probes and execute a physical action (e.g. robot.goto without dry_run=True or robot.gripper) now; the harness will not execute a plan or retry for you.\n"
                "Latest acknowledged public robot state (not a planned target): " +
                json.dumps(after, sort_keys=True, allow_nan=False))
        return {"text": text, "evidence_refs": references, "remaining_steps": remaining,
                "remaining_replies": replies, "remaining_actor_seconds": seconds}

    def _settings_record(self) -> dict[str, Any]:
        s = {f.name: getattr(self.s, f.name) for f in fields(self.s)}
        s.pop("api_key_file", None)
        if self.compact_progress_history:
            s["compact_progress_history"] = True
        if self.gateway is not None:
            s["sent"] = self.gateway.settings()  # what every request carried
        return s


def _clip(text: str) -> str:
    if len(text) <= TOOL_TEXT_MAX:
        return text
    head = text[: TOOL_TEXT_MAX * 5 // 8]
    tail = text[-TOOL_TEXT_MAX * 3 // 8:]
    return f"{head}\n[... {len(text) - len(head) - len(tail)} characters cut ...]\n{tail}"
