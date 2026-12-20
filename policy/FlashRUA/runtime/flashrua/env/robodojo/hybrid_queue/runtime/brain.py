"""Full-Duplex Streaming Brain for StreamRUA.

Orchestrates:
  - Incremental SSE command streaming (`LineParser`) vs blocking complete-response ablation
  - Concurrent pre-execution Safety Gate (`assess_preliminary` || streaming, `finalize_jit` at commit)
  - Per-line Evidence Contracts & JIT 3D pose re-binding (`EvidenceAdmission`)
  - Epoch-bound cancellation & mid-stream `needs_replan` watchdog (`aclose()` + queue flush)
  - Optional speculative overlapped `early_done` verification (behind asyncio.Event hold gate)
  - Post-`done` `step_done` verification & repeated-action stuck guard
  - Complete Six-Clock instrumentation (`ActionTiming`, `TTFM`, idle-wait ratio)
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Protocol

from ..clock import ActionTiming, SessionClock
from ..commands import Command, LineParser, MUTATING_VERBS, Rejected
from ..decide.base import Decider
from ..perception.ring import ObservationRing
from ..perception.scene_table import render_som_overlay
from ..providers.base import Message, Provider
from ..safety.gate import SafetyGate
from ..telemetry import Telemetry
from ..types import ActionReceipt, Frame, ProprioState, SceneSnapshot
from .evidence import AdmittedAction, EvidenceAdmission
from .finish_audit import run_finish_audit
from .prompt import SYSTEM_PROMPT, build_context, build_system_prompt

# Dual-arm bimanual DSL verbs supported only by executors exposing `active_held_grasp_offset_xy`.
_BIMANUAL_ONLY_VERBS = frozenset(
    {
        "tilt",
        "pour",
        "push",
        "arm",
        "handover",
        "home",
        "park",
        "servo",
        "pick",
        "pick_rim",
        "pick_side",
        "place",
        "pose",
        "dual_move",
    }
)


class RobotExecutor(Protocol):
    """Single physical execution authority bridging Brain <-> Simulator/Robot."""

    def live_scene(self) -> SceneSnapshot: ...
    def live_proprio(self) -> ProprioState | None: ...
    def is_done(self) -> bool: ...
    def is_episode_end(self) -> bool: ...
    def pop_disturbance_fault(self) -> str | None: ...
    def pop_instruction_override(self) -> tuple[str, float] | None: ...
    async def refresh_scene_query(self, phrase: str) -> str: ...
    async def refresh_scene_ref(self, ref: str) -> str: ...
    async def execute_admitted(self, admitted: AdmittedAction, *, epoch: int, cancel_ev: asyncio.Event) -> ActionReceipt: ...
    async def hold_step_while_idle(self) -> None: ...


_VALID_THINKING_LEVELS = frozenset({"off", "low", "medium", "high", "xhigh", "max"})
_VALID_THINKING_POLICIES = frozenset({"off", "low", "medium", "high", "xhigh", "max", "adaptive"})


@dataclass
class BrainConfig:
    max_turns: int = 24
    max_seconds: float = 300.0
    max_tokens: int = 512
    max_lines_per_turn: int = 6
    # Dispatch ablation mode:
    #   "complete"        -> wait for entire LLM response before dispatching line 1
    #   "stream_global"   -> stream line-by-line, but invalidate queue on any scene snapshot change
    #   "stream_evidence" -> full StreamRUA (line streaming + per-line evidence contracts + JIT re-binding)
    dispatch_mode: str = "stream_evidence"
    # General reasoning/thinking interface (shared across all embodiments & providers):
    #   thinking_policy: "off" | "low" | "medium" | "high" | "adaptive"
    #   In "adaptive" mode, initial warmup / post-fault / post-closeup / post-stage turns use
    #   `thinking_high_level`, while clean continuation turns use `thinking_base_level`.
    thinking_policy: str = "off"
    thinking_high_level: str = "low"
    thinking_base_level: str = "off"
    thinking_warmup_turns: int = 1
    thinking_budget_guard_s: float = 0.0
    # Optional explicit max_tokens for thinking turns (0 = tier defaults: low=2048, medium=4096, high=16384)
    thinking_max_tokens: int = 0
    enable_replan_watch: bool = True
    enable_early_done: bool = False
    enable_skill_lane: bool = False
    enable_som: bool = True
    has_sam3: bool = True
    release_prompt_hint: bool = True
    verify_done: bool = True
    replan_poll_s: float = 0.05
    embodiment_summary: str | None = None
    supports_composite_pick_place: bool = False
    frame_convention_note: str | None = None
    env_prompt_notes: str = ""
    enable_no_gain_guard: bool = False
    enable_history: bool = False
    max_history_turns: int = 36
    max_history_images: int = 84
    # When > 0, retain full chronological text history up to `max_history_turns` while keeping
    # images only on pinned Turn 1 + the most recent `history_image_horizon` historical turns
    # (stripping images from middle turns to cut prefill cost without losing episodic text memory).
    history_image_horizon: int = 0
    # Zero-oracle, zero-history adversarial Visual Critic invoked ONLY when the planner claims `done`.
    enable_finish_audit: bool = False
    finish_audit_max_calls: int = 2
    finish_audit_thinking: str = "high"

    def __post_init__(self) -> None:
        self.thinking_policy = str(self.thinking_policy).strip().lower()
        self.thinking_high_level = str(self.thinking_high_level).strip().lower()
        self.thinking_base_level = str(self.thinking_base_level).strip().lower()
        if self.thinking_policy not in _VALID_THINKING_POLICIES:
            raise ValueError(f"Invalid thinking_policy {self.thinking_policy!r}; expected one of {sorted(_VALID_THINKING_POLICIES)}")
        if self.thinking_high_level not in _VALID_THINKING_LEVELS:
            raise ValueError(f"Invalid thinking_high_level {self.thinking_high_level!r}; expected one of {sorted(_VALID_THINKING_LEVELS)}")
        if self.thinking_base_level not in _VALID_THINKING_LEVELS:
            raise ValueError(f"Invalid thinking_base_level {self.thinking_base_level!r}; expected one of {sorted(_VALID_THINKING_LEVELS)}")
        self.thinking_warmup_turns = max(0, int(self.thinking_warmup_turns))
        self.thinking_budget_guard_s = max(0.0, float(self.thinking_budget_guard_s))
        self.thinking_max_tokens = max(0, int(self.thinking_max_tokens))
        self.history_image_horizon = max(0, int(self.history_image_horizon))
        self.finish_audit_max_calls = max(0, int(self.finish_audit_max_calls))
        self.finish_audit_thinking = str(self.finish_audit_thinking).strip().lower()
        if self.finish_audit_thinking not in _VALID_THINKING_LEVELS:
            raise ValueError(
                f"Invalid finish_audit_thinking {self.finish_audit_thinking!r}; expected one of {sorted(_VALID_THINKING_LEVELS)}"
            )


@dataclass
class RunResult:
    status: str  # "success" | "done" | "max_turns" | "budget" | "timeout" | "stuck" | "error"
    success: bool = False
    summary: str = ""
    turns: int = 0
    commands_parsed: int = 0
    commands_dispatched: int = 0
    commands_rebound: int = 0
    commands_invalidated: int = 0
    safety_denials: int = 0
    midstream_preemptions: int = 0
    early_done_hits: int = 0
    vla_skill_calls: int = 0
    vla_skill_steps: int = 0
    override_react_ms: float | None = None
    ttfm_ms: float | None = None
    wall_s: float = 0.0
    idle_wait_s: float = 0.0
    sim_steps: int = 0
    timings: list[ActionTiming] = field(default_factory=list)
    error: str | None = None


class StreamRUABrain:
    """Full-duplex streaming robot planner & execution coordinator."""

    def __init__(
        self,
        *,
        provider: Provider,
        decider: Decider | None,
        ring: ObservationRing,
        executor: RobotExecutor,
        gate: SafetyGate,
        admission: EvidenceAdmission,
        clock: SessionClock,
        config: BrainConfig | None = None,
        telemetry: Telemetry | None = None,
    ) -> None:
        self.provider = provider
        self.decider = decider
        self.ring = ring
        self.executor = executor
        self.gate = gate
        self.admission = admission
        self.clock = clock
        self.cfg = config or BrainConfig()
        self.telemetry = telemetry

        self.task: str = ""
        self.epoch: int = 0
        self.held_ref: str | None = None
        self.held_grasp_offset_xy: tuple[float, float] = (0.0, 0.0)
        self.confirmed: list[str] = []
        self.feedback: list[str] = []
        self.timings: list[ActionTiming] = []
        self._history: list[Message] = []
        self._confirmed_turn_start: int = 0

        self._had_fault_prev_turn: bool = False
        self._had_closeup_prev_turn: bool = False
        self._consecutive_fault_turns: int = 0
        self._stage_completed_prev_turn: bool = False
        self._turn_stage_completed: bool = False
        self._turn_inspects: int = 0
        self._turn_inspects_refreshed: int = 0
        self._turn_fault_sigs: list[str] = []
        self._prev_fault_sigs: list[str] = []
        self._fault_repeat_streak: int = 0
        self._turn_mutated: bool = False
        self._done_summary: str | None = None
        self._prev_actions: list[str] = []
        self._turn_actions: list[str] = []
        self._repeat_streak: int = 0
        self._failed_queries: dict[str, int] = {}
        self._turn_cmd_sigs: list[str] = []
        self._turn_cmd_verbs: list[str] = []
        self._turn_steps: int = 0
        self._last_turn_sig: tuple[str, ...] = ()
        self._no_gain_streak: int = 0
        self._wait_streak: int = 0
        self._pure_query_streak: int = 0
        self._readonly_zero_step_streak: int = 0
        self._seen_readonly_since_step: set[str] = set()
        self._turn_start_proprio: ProprioState | None = None
        self._turn_start_vis_refs: frozenset[str] = frozenset()
        self._turn_start_vis_ids: frozenset[int] = frozenset()
        self._turn_start_held: str | None = None

        self._ttfm_ms: float | None = None
        self._run_t0: float = 0.0
        self._commands_parsed = 0
        self._commands_dispatched = 0
        self._commands_rebound = 0
        self._commands_invalidated = 0
        self._safety_denials = 0
        self._midstream_preemptions = 0
        self._last_preempt_epoch = -1
        self._early_done_hits = 0
        self._vla_skill_calls = 0
        self._vla_skill_steps = 0
        self._override_react_ms: float | None = None
        self._idle_wait_s = 0.0
        self._initial_head_png: bytes | None = None
        self._finish_audit_calls: int = 0
        self._last_audit_step: int = -1
        self._hold: asyncio.Event | None = None

    def _log(self, kind: str, **fields) -> None:
        if self.telemetry is not None:
            self.telemetry.event(kind, **fields)

    def _select_history_prefix(self, cur_img_count: int) -> list[Message]:
        """Return bounded chronological (user, assistant) history prefix pinning Turn 1 for KV-cache & memory."""
        if not self._history:
            return []
        max_turns = max(1, int(self.cfg.max_history_turns))
        max_imgs = max(cur_img_count, int(self.cfg.max_history_images))
        img_horizon = int(self.cfg.history_image_horizon)
        pairs = [
            (self._history[i], self._history[i + 1])
            for i in range(0, len(self._history) - 1, 2)
        ]
        if not pairs:
            return []
        if img_horizon > 0:
            # Decoupled text/image episodic memory: preserve full text up to `max_turns`
            # (always pinning Turn 1) while retaining images only on Turn 1 + latest `img_horizon` turns.
            if len(pairs) <= max_turns:
                ordered = list(pairs)
            else:
                ordered = [pairs[0]] + list(pairs[-(max_turns - 1) :])
            keep_img_indices: set[int] = set()
            used_imgs = cur_img_count
            if ordered and used_imgs + len(ordered[0][0].images) <= max_imgs:
                keep_img_indices.add(0)
                used_imgs += len(ordered[0][0].images)
            tail_start = max(1, len(ordered) - img_horizon)
            for idx in range(len(ordered) - 1, tail_start - 1, -1):
                n_img = len(ordered[idx][0].images)
                if used_imgs + n_img <= max_imgs:
                    keep_img_indices.add(idx)
                    used_imgs += n_img
            out: list[Message] = []
            for idx, (u_msg, a_msg) in enumerate(ordered):
                if idx in keep_img_indices or not u_msg.images:
                    out.append(u_msg)
                else:
                    out.append(Message(u_msg.role, u_msg.content, images=()))
                out.append(a_msg)
            return out

        selected_head: list[tuple[Message, Message]] = []
        used_imgs = cur_img_count
        # Always pin Turn 1 (initial image, goal, initial robot state & scene) when it fits image budget
        t1 = pairs[0]
        if used_imgs + len(t1[0].images) <= max_imgs:
            selected_head.append(t1)
            used_imgs += len(t1[0].images)
        rem_slots = max(0, max_turns - len(selected_head))
        selected_tail_rev: list[tuple[Message, Message]] = []
        if rem_slots > 0 and len(pairs) > 1:
            for pair in reversed(pairs[1:]):
                if len(selected_tail_rev) >= rem_slots:
                    break
                n_img = len(pair[0].images)
                if used_imgs + n_img > max_imgs:
                    break
                selected_tail_rev.append(pair)
                used_imgs += n_img
        ordered = selected_head + list(reversed(selected_tail_rev))
        out = []
        for u_msg, a_msg in ordered:
            out.append(u_msg)
            out.append(a_msg)
        return out

    def _max_tokens_for_thinking(self, thinking: str) -> int:
        """Resolve per-turn max_tokens so low/medium/high reasoning chains do not truncate mid-thought."""
        if thinking == "off":
            return self.cfg.max_tokens
        if self.cfg.thinking_max_tokens > 0:
            return max(self.cfg.max_tokens, self.cfg.thinking_max_tokens)
        low_floor = 4096 if self.cfg.enable_history else 2048
        tier_floor = {"low": low_floor, "medium": 4096, "high": 16384, "xhigh": 16384, "max": 16384}.get(thinking, low_floor)
        return max(self.cfg.max_tokens, tier_floor)

    def _thinking_for_turn(self, turn: int) -> str:
        pol = self.cfg.thinking_policy
        if pol in _VALID_THINKING_LEVELS:
            resolved = pol
        else:
            # Adaptive policy: 1-indexed turn <= thinking_warmup_turns or recovery/closeup turns
            # (plus stage-completion wakeup when base level is "off" so done-verification gets reasoning)
            is_elevated = (
                turn <= self.cfg.thinking_warmup_turns
                or self._had_fault_prev_turn
                or self._had_closeup_prev_turn
                or (self._stage_completed_prev_turn and self.cfg.thinking_base_level == "off")
            )
            resolved = self.cfg.thinking_high_level if is_elevated else self.cfg.thinking_base_level
        if resolved == "high" and self.cfg.thinking_budget_guard_s > 0.0 and self._run_t0 > 0.0:
            rem_s = float(self.cfg.max_seconds) - max(0.0, float(self.clock.now() - self._run_t0))
            if rem_s < self.cfg.thinking_budget_guard_s:
                return "low"
        return resolved

    def _is_repeat_blocked(self, cmd: Command) -> bool:
        i = len(self._turn_actions)
        if not self.cfg.enable_no_gain_guard:
            self._turn_actions.append(cmd.canonical)
            return self._repeat_streak >= 1 and self._turn_actions == self._prev_actions[: i + 1]
        # Gated mode: only actions that actually executed with physical steps count towards
        # the repeat/stuck streak (see _record_executed_action); do not mutate here.
        candidate = self._turn_actions + [cmd.canonical]
        return self._repeat_streak >= 1 and candidate == self._prev_actions[: i + 1]

    def _record_executed_action(self, cmd: Command, receipt) -> None:
        if not self.cfg.enable_no_gain_guard or cmd.verb == "wait":
            return
        if getattr(receipt, "status", None) == "completed" and int(getattr(receipt, "steps_executed", 0) or 0) > 0:
            self._turn_actions.append(cmd.canonical)
        elif int(getattr(receipt, "steps_executed", 0) or 0) == 0:
            self._turn_fault_sigs.append(cmd.canonical)

    async def _dispatch_one(
        self,
        cmd: Command,
        timing: ActionTiming,
        plan_snapshot: SceneSnapshot,
        prelim_task: asyncio.Task,
        epoch: int,
        epoch_cancel: asyncio.Event,
    ) -> bool:
        """Admit, safety-finalize, and execute one candidate command. Returns False if epoch invalidated."""
        if epoch_cancel.is_set() or epoch != self.epoch or self.executor.is_done():
            prelim_task.cancel()
            timing.extra["status"] = "cancelled"
            self.timings.append(timing)
            return False

        # Wait for speculative early_done hold gate if active
        if self._hold is not None:
            await self._hold.wait()
            if epoch_cancel.is_set() or epoch != self.epoch:
                prelim_task.cancel()
                timing.extra["status"] = "early_done_discarded"
                self.timings.append(timing)
                return False

        # Repeated-action guard (exempt `wait` so legitimate waiting is never blocked)
        if cmd.mutating and cmd.verb != "wait" and self._is_repeat_blocked(cmd):
            prelim_task.cancel()
            timing.dispatched_t = self.clock.now()
            timing.extra["status"] = "repeat_skipped"
            self._had_fault_prev_turn = True
            self.confirmed.append(f"{cmd.canonical} (skipped: repeated without progress)")
            self.feedback.append(f"Repeated action skipped: {cmd.canonical}. Try a different pose or query.")
            self.timings.append(timing)
            epoch_cancel.set()
            return False

        if (
            self.cfg.enable_no_gain_guard
            and cmd.mutating
            and cmd.verb != "wait"
            and self._no_gain_streak >= 2
            and len(self._last_turn_sig) == 1
            and len(self._turn_cmd_sigs) == 0
            and cmd.canonical == self._last_turn_sig[0]
        ):
            prelim_task.cancel()
            timing.dispatched_t = self.clock.now()
            timing.extra["status"] = "repeat_skipped"
            self._had_fault_prev_turn = True
            self._turn_cmd_sigs.append(cmd.canonical)
            self._turn_cmd_verbs.append(cmd.verb)
            self.confirmed.append(f"{cmd.canonical} (skipped: repeated without gain)")
            self.feedback.append(f"Repeated no-gain action skipped: {cmd.canonical}. Choose a different action, target, or pose.")
            self.timings.append(timing)
            epoch_cancel.set()
            return False

        # Handle non-physical commands cleanly
        if cmd.verb == "query":
            prelim_task.cancel()
            norm_q = " ".join(str(cmd.args["phrase"]).lower().split())
            if (
                self._failed_queries.get(norm_q, 0) >= 1
                or (
                    self.cfg.enable_no_gain_guard
                    and (
                        self._pure_query_streak >= 4
                        or (self._no_gain_streak >= 2 and self._last_turn_sig == (cmd.canonical,))
                    )
                )
            ):
                timing.dispatched_t = self.clock.now()
                timing.exec_done_t = timing.dispatched_t
                timing.extra["status"] = "repeat_query_skipped"
                self._had_fault_prev_turn = True
                self._turn_cmd_sigs.append(cmd.canonical)
                self._turn_cmd_verbs.append("query")
                self.confirmed.append(f"{cmd.canonical} (skipped: repeated unproductive query)")
                self.feedback.append(
                    f"Query {cmd.args['phrase']!r} skipped (repeated/unproductive query loop); do NOT query again — "
                    "act immediately using an existing scene ref or direct XYZ coordinates (move/pick/push)."
                )
                self.timings.append(timing)
                epoch_cancel.set()
                return False
            self._turn_cmd_sigs.append(cmd.canonical)
            self._turn_cmd_verbs.append("query")
            timing.dispatched_t = self.clock.now()
            msg = await self.executor.refresh_scene_query(cmd.args["phrase"])
            timing.exec_done_t = self.clock.now()
            timing.extra["status"] = "ok"
            low_msg = str(msg).lower()
            unproductive = (
                "no mask" in low_msg
                or "0 mask" in low_msg
                or "0 detections" in low_msg
                or (self.cfg.enable_no_gain_guard and "updated existing badge" in low_msg)
            )
            if unproductive:
                self._failed_queries[norm_q] = self._failed_queries.get(norm_q, 0) + 1
            else:
                self._failed_queries.pop(norm_q, None)
            self.confirmed.append(f"{cmd.canonical} ({msg})")
            self.timings.append(timing)
            # Yield turn after query so planner sees the newly grounded ref
            epoch_cancel.set()
            return False

        # Enforce strict queue boundary after inspect: allow up to 2 consecutive inspects,
        # then yield BEFORE dispatching any non-inspect command in the same turn.
        if self._turn_inspects > 0 and cmd.verb != "inspect":
            prelim_task.cancel()
            timing.dispatched_t = self.clock.now()
            timing.extra["status"] = "flushed_after_inspect"
            self.timings.append(timing)
            epoch_cancel.set()
            return False

        if cmd.verb == "inspect":
            prelim_task.cancel()
            timing.dispatched_t = self.clock.now()
            if self.cfg.enable_no_gain_guard:
                self._turn_cmd_sigs.append(cmd.canonical)
                self._turn_cmd_verbs.append("inspect")
                if self._readonly_zero_step_streak >= 3 and cmd.canonical in self._seen_readonly_since_step:
                    timing.exec_done_t = timing.dispatched_t
                    timing.extra["status"] = "readonly_blocked"
                    self._had_fault_prev_turn = True
                    self.confirmed.append(f"{cmd.canonical} (blocked: repeated zero-step inspect)")
                    self.feedback.append(
                        f"Blocked repeated zero-step {cmd.canonical!r}: inspect/observe advance 0 simulation steps. "
                        "Use wait <steps> to advance dynamic scenes or active demonstrations, or emit a physical action now."
                    )
                    self.timings.append(timing)
                    epoch_cancel.set()
                    return False
                self._seen_readonly_since_step.add(cmd.canonical)
            msg = await self.executor.refresh_scene_ref(cmd.args["ref"])
            self._had_closeup_prev_turn = True
            timing.exec_done_t = self.clock.now()
            timing.extra["status"] = "ok"
            self.confirmed.append(f"{cmd.canonical} ({msg})")
            self.timings.append(timing)
            self._turn_inspects += 1
            low_msg = str(msg).lower()
            if "refresh_failed" not in low_msg and "not in scene table" not in low_msg:
                self._turn_inspects_refreshed += 1
            if self._turn_inspects >= 2:
                epoch_cancel.set()
                return False
            return True

        if cmd.verb == "zoom":
            prelim_task.cancel()
            timing.dispatched_t = self.clock.now()
            zoom_fn = getattr(self.executor, "zoom_camera", None)
            if zoom_fn is None:
                msg = "zoom unsupported by this executor"
            else:
                msg = await zoom_fn(
                    cmd.args["camera"],
                    cmd.args["x1"],
                    cmd.args["y1"],
                    cmd.args["x2"],
                    cmd.args["y2"],
                )
            self._had_closeup_prev_turn = True
            timing.exec_done_t = self.clock.now()
            timing.extra["status"] = "ok"
            self.confirmed.append(f"{cmd.canonical} ({msg})")
            self.timings.append(timing)
            epoch_cancel.set()
            return False

        if cmd.verb == "measure":
            prelim_task.cancel()
            timing.dispatched_t = self.clock.now()
            meas_fn = getattr(self.executor, "measure_pixel_3d", None)
            if meas_fn is None:
                msg = "measure unsupported by this executor"
            else:
                msg = await meas_fn(cmd.args["u_norm"], cmd.args["v_norm"])
            timing.exec_done_t = self.clock.now()
            timing.extra["status"] = "ok"
            self.confirmed.append(f"{cmd.canonical} ({msg})")
            self.timings.append(timing)
            epoch_cancel.set()
            return False

        if cmd.verb == "observe":
            prelim_task.cancel()
            timing.dispatched_t = self.clock.now()
            if self.cfg.enable_no_gain_guard:
                self._turn_cmd_sigs.append("observe")
                self._turn_cmd_verbs.append("observe")
                if self._readonly_zero_step_streak >= 3 and "observe" in self._seen_readonly_since_step:
                    timing.exec_done_t = timing.dispatched_t
                    timing.extra["status"] = "readonly_blocked"
                    self._had_fault_prev_turn = True
                    self.confirmed.append("observe (blocked: repeated zero-step observe)")
                    self.feedback.append(
                        "Blocked repeated zero-step 'observe': observe advances 0 simulation steps. "
                        "Use wait <steps> to advance dynamic scenes or active demonstrations, or emit a physical action now."
                    )
                    self.timings.append(timing)
                    epoch_cancel.set()
                    return False
                self._seen_readonly_since_step.add("observe")
            timing.exec_done_t = timing.dispatched_t
            timing.extra["status"] = "observe"
            self.confirmed.append("observe (ok)")
            self.timings.append(timing)
            epoch_cancel.set()
            return False

        if cmd.verb == "done":
            prelim_task.cancel()
            timing.dispatched_t = self.clock.now()
            timing.exec_done_t = timing.dispatched_t
            timing.extra["status"] = "done_claimed"
            self._done_summary = cmd.args.get("summary") or "done"
            self.confirmed.append(f"{cmd.canonical} (claimed)")
            self.timings.append(timing)
            return True

        # 1. Per-line Evidence Admission + JIT 3D Pose Re-Binding against LIVE state
        live_scene = self.executor.live_scene()
        live_proprio = self.executor.live_proprio()
        admitted = self.admission.admit(
            cmd,
            plan_snapshot=plan_snapshot,
            live_snapshot=live_scene,
            live_proprio=live_proprio,
            now_t=self.clock.now(),
            held_grasp_offset_xy=self.held_grasp_offset_xy if self.held_ref is not None else (0.0, 0.0),
        )
        if not admitted.ok:
            prelim_task.cancel()
            self._commands_invalidated += 1
            timing.dispatched_t = self.clock.now()
            timing.extra["status"] = "invalidated"
            timing.extra["reason"] = admitted.reason
            self.confirmed.append(f"{cmd.canonical} (invalidated: {admitted.reason})")
            self.feedback.append(f"Plan invalidated before {cmd.canonical}: {admitted.reason}. Re-plan from fresh state.")
            self.timings.append(timing)
            self._log("evidence_invalidated", epoch=epoch, cmd=cmd.canonical, reason=admitted.reason)
            if self.cfg.enable_no_gain_guard:
                self._turn_fault_sigs.append(cmd.canonical)
            if admitted.invalidate_epoch:
                self._had_fault_prev_turn = True
                epoch_cancel.set()
            return False

        if admitted.rebound_drift_m > 0.002:
            self._commands_rebound += 1
            timing.extra["rebound_cm"] = round(admitted.rebound_drift_m * 100.0, 2)

        # 2. Await overlapped preliminary safety check & run JIT safety finalization
        prelim = await prelim_task
        verdict = self.gate.finalize_jit(
            cmd,
            prelim,
            target_xyz=admitted.target_xyz,
            live_proprio=live_proprio,
            live_scene=live_scene,
            held_ref=self.held_ref,
        )
        timing.gate_done_t = self.clock.now()
        timing.extra["verdict"] = verdict.action
        timing.extra["gate_backend"] = verdict.backend
        if verdict.action == "deny":
            self._safety_denials += 1
            self._had_fault_prev_turn = True
            timing.dispatched_t = timing.gate_done_t
            timing.extra["status"] = "safety_denied"
            timing.extra["reason"] = verdict.reason
            self.confirmed.append(f"{cmd.canonical} (DENIED: {verdict.reason})")
            self.feedback.append(f"SAFETY GATE: {verdict.reason}")
            self.timings.append(timing)
            self._log("safety_denied", epoch=epoch, cmd=cmd.canonical, reason=verdict.reason, recovery=verdict.recovery)
            if self.cfg.enable_no_gain_guard:
                self._turn_fault_sigs.append(cmd.canonical)
            # Invalidate rest of turn so queued post-release lines (like lift/done) never execute!
            epoch_cancel.set()
            return False

        # 3. Single execution authority handoff
        timing.dispatched_t = self.clock.now()
        self._commands_dispatched += 1
        self._turn_mutated = True
        self._turn_cmd_sigs.append(cmd.canonical)
        self._turn_cmd_verbs.append(cmd.verb)
        receipt = await self.executor.execute_admitted(admitted, epoch=epoch, cancel_ev=epoch_cancel)
        if cmd.verb == "servo" and cmd.args.get("mode") == "look" and receipt.ok:
            self._had_closeup_prev_turn = True
        elif cmd.verb == "wait" and receipt.ok and "filmstrip" in (receipt.detail or "").lower():
            self._had_closeup_prev_turn = True
        self._turn_steps += int(receipt.steps_executed)
        if receipt.steps_executed > 0:
            self._failed_queries.clear()
        timing.phys_resp_t = receipt.phys_onset_t or timing.dispatched_t
        timing.exec_done_t = receipt.finished_t or self.clock.now()
        timing.extra["status"] = receipt.status
        timing.extra["steps"] = receipt.steps_executed
        if receipt.fault_code:
            timing.extra["fault"] = receipt.fault_code
        self._record_executed_action(cmd, receipt)

        if self._ttfm_ms is None and receipt.steps_executed > 0:
            self._ttfm_ms = round(((timing.phys_resp_t or timing.dispatched_t) - self._run_t0) * 1000.0, 1)

        # Update held_ref and rigid grasp-to-center XY offset from physical receipt
        if cmd.verb == "close":
            if receipt.ok:
                self.held_ref = receipt.held_ref
                ref = cmd.args.get("ref")
                el = live_scene.get(ref) if ref else None
                if el is not None and receipt.end_proprio is not None:
                    ex, ey, _ = receipt.end_proprio.eef_pos
                    self.held_grasp_offset_xy = (
                        round(ex - el.center_xyz[0], 4),
                        round(ey - el.center_xyz[1], 4),
                    )
                else:
                    self.held_grasp_offset_xy = (0.0, 0.0)
            else:
                self.held_ref = None
                self.held_grasp_offset_xy = (0.0, 0.0)
        elif cmd.verb == "open" and receipt.ok:
            self.held_ref = None
            self.held_grasp_offset_xy = (0.0, 0.0)
        elif hasattr(self.executor, "active_held_grasp_offset_xy") and cmd.verb in (
            "arm",
            "handover",
            "home",
            "park",
            "pick",
            "pick_rim",
            "pick_side",
            "place",
            "reach",
            "move",
            "press",
            "pose",
            "dual_move",
        ):
            self.held_ref = receipt.held_ref
            self.held_grasp_offset_xy = self.executor.active_held_grasp_offset_xy()
        elif cmd.verb == "skill":
            self._vla_skill_calls += 1
            self._vla_skill_steps += receipt.steps_executed
            # Reconcile held_ref from post-skill physical proprioception
            self.held_ref = receipt.held_ref
            self.held_grasp_offset_xy = (0.0, 0.0)
        elif receipt.fault_code in ("proprio_slip", "empty_grasp"):
            if hasattr(self.executor, "active_held_grasp_offset_xy"):
                self.held_ref = receipt.held_ref
                self.held_grasp_offset_xy = self.executor.active_held_grasp_offset_xy()
            else:
                self.held_ref = None
                self.held_grasp_offset_xy = (0.0, 0.0)

        self.confirmed.append(f"{cmd.canonical} ({receipt.status}{': ' + receipt.detail if receipt.detail else ''})")
        self.timings.append(timing)
        self._log(
            "action_done",
            epoch=epoch,
            cmd=cmd.canonical,
            status=receipt.status,
            fault=receipt.fault_code,
            detail=(receipt.detail or "")[:180],
            steps=receipt.steps_executed,
            clocks=timing.clocks(),
        )

        if self.executor.is_episode_end():
            epoch_cancel.set()
            return False

        if not receipt.ok:
            if receipt.status == "preempted" and not epoch_cancel.is_set():
                epoch_cancel.set()
            if receipt.status == "preempted" and self._last_preempt_epoch != epoch:
                self._last_preempt_epoch = epoch
                self._midstream_preemptions += 1
                self._log("midstream_preempt", epoch=epoch, source="executor_inline", reason=receipt.detail)
            self._had_fault_prev_turn = True
            self._turn_stage_completed = False
            self.feedback.append(f"{cmd.canonical} stopped ({receipt.status}/{receipt.fault_code}): {receipt.detail}")
            epoch_cancel.set()
            return False

        if cmd.verb in ("open", "press", "place"):
            self._turn_stage_completed = True

        # After a closed-loop VLA skill completes, cleanly yield to re-observe before lane switch
        if cmd.verb == "skill":
            epoch_cancel.set()
            return False

        return True

    async def _replan_watch(self, *, epoch: int, epoch_cancel: asyncio.Event, request_t: float) -> None:
        """Continuous zero-blind-window watchdog for physical faults & target shifts."""
        checked_seq = 0
        while not epoch_cancel.is_set() and epoch == self.epoch and not self.executor.is_done():
            await asyncio.sleep(self.cfg.replan_poll_s)
            # 0. Live mid-flight human instruction override (highest priority)
            pop_ov = getattr(self.executor, "pop_instruction_override", None)
            if pop_ov is not None:
                ov = pop_ov()
                if ov is not None:
                    new_task, inject_t = ov
                    self.task = new_task
                    self._failed_queries.clear()
                    self._last_turn_sig = ()
                    self._no_gain_streak = 0
                    self._wait_streak = 0
                    self._pure_query_streak = 0
                    self._had_fault_prev_turn = True
                    react_ms = round((self.clock.now() - inject_t) * 1000.0, 1)
                    if self._override_react_ms is None:
                        self._override_react_ms = react_ms
                    if self._last_preempt_epoch != epoch:
                        self._last_preempt_epoch = epoch
                        self._midstream_preemptions += 1
                    self._had_fault_prev_turn = True
                    self.feedback.append(
                        f"HUMAN OVERRIDE: Task changed mid-execution to '{new_task}'. "
                        "Abandon previous target immediately and execute the new goal."
                    )
                    self._log("instruction_override", epoch=epoch, new_task=new_task, react_ms=react_ms)
                    epoch_cancel.set()
                    return
            # 1. Deterministic 0-ms physical disturbance / slip check from executor
            fault = self.executor.pop_disturbance_fault()
            if fault:
                if self._last_preempt_epoch != epoch:
                    self._last_preempt_epoch = epoch
                    self._midstream_preemptions += 1
                self._had_fault_prev_turn = True
                self.feedback.append(f"Mid-stream physical preemption: {fault}. Re-plan from fresh observation.")
                self._log("midstream_preempt", epoch=epoch, source="proprio_or_track", reason=fault)
                epoch_cancel.set()
                return
            # 2. Optional visual/ROI decider check when target ROI jumps unexpectedly
            f = self.ring.newest()
            if f is None or f.seq <= checked_seq or f.t <= request_t:
                continue
            checked_seq = f.seq
            roi_score = float(f.meta.get("roi_score", 0.0))
            if self.decider is not None and roi_score >= 14.0:
                res = await self.decider.needs_replan(
                    task=self.task,
                    plan_lines=self._turn_actions[-4:] or [self.task],
                    frame=f,
                    proprio=f.proprio,
                    epoch=epoch,
                )
                if res.verdict == "REPLAN" and epoch == self.epoch:
                    self._midstream_preemptions += 1
                    self._had_fault_prev_turn = True
                    self.feedback.append(f"Mid-stream visual replan ({res.backend}): {res.reason}")
                    self._log("midstream_preempt", epoch=epoch, source=res.backend, reason=res.reason, ms=res.latency_ms)
                    epoch_cancel.set()
                    return

    async def _run_turn(self, turn: int) -> None:
        self.epoch += 1
        epoch = self.epoch
        epoch_cancel = asyncio.Event()

        frame = self.ring.newest()
        if frame is None:
            frame = await self.ring.wait_first(timeout=5.0)
        if frame is None:
            raise RuntimeError("No frames available in ObservationRing")

        plan_snapshot = self.executor.live_scene()
        live_proprio = self.executor.live_proprio()
        request_t = self.clock.now()

        # Close feedback clock on previous actions whose effect this request now observes
        for t in self.timings:
            if t.feedback_t is None and (t.exec_done_t is not None or t.phys_resp_t is not None):
                t.feedback_t = request_t

        status_fn = getattr(self.executor, "status_note", None)
        extra_status = str(status_fn()) if callable(status_fn) else ""
        # Under multi-turn history, each turn's user message records ALL receipts from the previous turn
        # (never truncated by confirmed[-10:]) while Turn 1..t-1 remain permanently in self._history.
        turn_confirmed = (
            self.confirmed[self._confirmed_turn_start:]
            if self.cfg.enable_history
            else self.confirmed
        )
        self._confirmed_turn_start = len(self.confirmed)
        ctx = build_context(
            task=self.task,
            frame=frame,
            scene=plan_snapshot,
            proprio=live_proprio,
            held_ref=self.held_ref,
            turn=turn,
            max_turns=self.cfg.max_turns,
            confirmed=turn_confirmed,
            feedback=self.feedback,
            extra_status=extra_status,
        )
        self.feedback = []
        self._turn_actions = []
        self._turn_cmd_sigs = []
        self._turn_cmd_verbs = []
        self._turn_steps = 0
        if self._initial_head_png is None and frame.agentview_png:
            self._initial_head_png = frame.agentview_png
        self._turn_start_proprio = live_proprio
        self._turn_start_vis_refs = frozenset(el.ref for el in plan_snapshot.elements.values() if el.visible)
        self._turn_start_vis_ids = frozenset(el.obj_id for el in plan_snapshot.elements.values() if el.visible)
        self._turn_start_held = self.held_ref
        thinking = self._thinking_for_turn(turn)
        # Clear AFTER consuming previous turn's flags so adaptive thinking wakes up once, then drops back to low!
        self._had_fault_prev_turn = False
        self._had_closeup_prev_turn = False
        sys_prompt = build_system_prompt(
            self.cfg.enable_skill_lane,
            has_sam3=self.cfg.has_sam3,
            release_prompt_hint=self.cfg.release_prompt_hint,
            embodiment_summary=self.cfg.embodiment_summary,
            supports_composite_pick_place=self.cfg.supports_composite_pick_place,
            frame_convention_note=self.cfg.frame_convention_note,
            env_prompt_notes=self.cfg.env_prompt_notes,
        )
        self._log("turn_start", turn=turn, epoch=epoch, frame_seq=frame.seq, thinking=thinking, mode=self.cfg.dispatch_mode)

        parser = LineParser()
        cand_queue: asyncio.Queue = asyncio.Queue()
        n_cmds = 0
        done_queued = False
        assessments: list[asyncio.Task] = []

        async def dispatcher() -> None:
            while True:
                item = await cand_queue.get()
                if item is None:
                    return
                cmd, timing, prelim = item
                ok = await self._dispatch_one(cmd, timing, plan_snapshot, prelim, epoch, epoch_cancel)
                if not ok:
                    # Drain and cancel remaining candidates from invalidated epoch
                    while not cand_queue.empty():
                        rem = cand_queue.get_nowait()
                        if rem is None:
                            return
                        _, r_t, r_p = rem
                        r_p.cancel()
                        r_t.extra["status"] = "flushed"
                        self.timings.append(r_t)
                    return

        disp_task = asyncio.create_task(dispatcher())
        watch_task = (
            asyncio.create_task(self._replan_watch(epoch=epoch, epoch_cancel=epoch_cancel, request_t=request_t))
            if self.cfg.enable_replan_watch
            else None
        )

        # In real-time mode, keep environment ticking safely while waiting for LLM first line
        async def idle_ticker() -> None:
            t_wait0 = self.clock.now()
            while not epoch_cancel.is_set() and self._commands_dispatched == disp_before and not self.executor.is_done():
                await self.executor.hold_step_while_idle()
                await asyncio.sleep(0.02)
            self._idle_wait_s += max(0.0, self.clock.now() - t_wait0)

        disp_before = self._commands_dispatched
        idle_task = asyncio.create_task(idle_ticker())

        # Attach non-privileged SAM3 Set-of-Mark (`o1`, `o2`, ...) overlay unless ablated (--no-som)
        pop_extras = getattr(self.executor, "pop_extra_pngs", None)
        extra_pngs = tuple(pop_extras()) if callable(pop_extras) else frame.extra_pngs
        planner_frame = Frame(
            seq=frame.seq,
            t=frame.t,
            sim_step=frame.sim_step,
            agentview_png=render_som_overlay(frame.agentview_png, plan_snapshot) if self.cfg.enable_som else frame.agentview_png,
            wrist_png=frame.wrist_png,
            width=frame.width,
            height=frame.height,
            changed=frame.changed,
            change_score=frame.change_score,
            proprio=frame.proprio,
            meta=frame.meta,
            extra_pngs=extra_pngs,
        )
        turn_max_tokens = self._max_tokens_for_thinking(thinking)
        user_msg: Message | None = None
        if self.cfg.enable_history:
            turn_imgs = (
                (planner_frame.agentview_png,)
                + ((planner_frame.wrist_png,) if planner_frame.wrist_png else ())
                + tuple(planner_frame.extra_pngs)
            )
            user_msg = Message("user", ctx, images=turn_imgs)
            hist_prefix = self._select_history_prefix(len(turn_imgs))
            messages = [Message("system", sys_prompt), *hist_prefix, user_msg]
            stream_images: list[Frame] = []
        else:
            messages = [Message("system", sys_prompt), Message("user", ctx)]
            stream_images = [planner_frame]
        stream = self.provider.stream(
            messages,
            images=stream_images,
            max_tokens=turn_max_tokens,
            thinking_mode=thinking,
        )
        line_start: float | None = None
        buffered_for_complete: list[tuple[Command, ActionTiming]] = []
        raw_text_parts: list[str] = []

        def enqueue_parsed(parsed: list[Command | Rejected], now: float, ls: float | None) -> None:
            nonlocal n_cmds, done_queued
            pt = getattr(self.provider, "timing", None)
            hdr_t = self.clock.from_mono(getattr(pt, "headers_at", None))
            fc_t = self.clock.from_mono(getattr(pt, "first_content_at", None))
            for item in parsed:
                if done_queued or n_cmds >= self.cfg.max_lines_per_turn:
                    continue
                if isinstance(item, Rejected):
                    self.feedback.append(f"Rejected line {item.raw!r}: {item.reason}")
                    self._log("line_rejected", turn=turn, epoch=epoch, raw=item.raw, reason=item.reason)
                    continue
                if not hasattr(self.executor, "active_held_grasp_offset_xy") and item.verb in _BIMANUAL_ONLY_VERBS:
                    reason = f"unknown verb {item.verb!r}"
                    self.feedback.append(f"Rejected line {item.raw!r}: {reason}")
                    self._log("line_rejected", turn=turn, epoch=epoch, raw=item.raw, reason=reason)
                    continue
                n_cmds += 1
                self._commands_parsed += 1
                timing = ActionTiming(
                    turn=turn,
                    index=n_cmds,
                    epoch=epoch,
                    command=item.canonical,
                    frame_t=frame.t,
                    request_t=request_t,
                    headers_t=hdr_t,
                    first_content_t=fc_t,
                    line_start_t=ls if ls is not None else now,
                    line_done_t=now,
                )
                if item.verb == "done":
                    done_queued = True
                if self.cfg.dispatch_mode == "complete":
                    buffered_for_complete.append((item, timing))
                else:
                    prelim = asyncio.create_task(
                        self.gate.assess_preliminary(
                            item,
                            task=self.task,
                            frame=frame,
                            scene=plan_snapshot,
                            proprio=live_proprio,
                            epoch=epoch,
                        )
                    )
                    assessments.append(prelim)
                    cand_queue.put_nowait((item, timing, prelim))

        stopped_early = False
        try:
            async for chunk in stream:
                now = self.clock.now()
                raw_text_parts.append(chunk)
                if epoch_cancel.is_set() or self.executor.is_done():
                    stopped_early = True
                    break
                if line_start is None and chunk.strip():
                    line_start = now
                if "\n" in chunk:
                    parsed = parser.feed(chunk)
                    enqueue_parsed(parsed, now, line_start)
                    line_start = now if parser.buffer.strip() else None
                else:
                    parser.feed(chunk)
                if done_queued or n_cmds >= self.cfg.max_lines_per_turn:
                    stopped_early = True
                    break
            else:
                enqueue_parsed(parser.flush(), self.clock.now(), line_start)

            # If a thinking turn exhausted tokens before producing any DSL line, step down cleanly:
            # high/medium -> low (4096 tokens) first to preserve reasoning quality, then off only as last resort.
            if (
                n_cmds == 0
                and thinking in ("low", "medium", "high", "xhigh", "max")
                and not epoch_cancel.is_set()
                and not self.executor.is_done()
            ):
                fallback_tiers: list[tuple[str, int]] = (
                    [("low", 4096), ("off", self.cfg.max_tokens)]
                    if thinking in ("max", "xhigh", "high", "medium")
                    else [("off", self.cfg.max_tokens)]
                )
                for fb_mode, fb_max_toks in fallback_tiers:
                    if n_cmds > 0 or epoch_cancel.is_set() or self.executor.is_done():
                        break
                    if self.cfg.enable_history:
                        # Reuse the exact immutable multi-turn messages + images=() to preserve KV prefix cache!
                        retry_msgs = messages
                        retry_images: list[Frame] = []
                    else:
                        retry_msgs = [
                            Message("system", sys_prompt),
                            Message(
                                "user",
                                ctx + "\n[Previous reply exhausted max_tokens. Keep reasoning very brief and output valid DSL command lines ONLY.]",
                            ),
                        ]
                        retry_images = [planner_frame]
                    retry_parser = LineParser()
                    retry_stream = self.provider.stream(
                        retry_msgs,
                        images=retry_images,
                        max_tokens=fb_max_toks,
                        thinking_mode=fb_mode,
                    )
                    r_line_start: float | None = None
                    r_stopped = False
                    try:
                        async for chunk in retry_stream:
                            now = self.clock.now()
                            raw_text_parts.append(chunk)
                            if epoch_cancel.is_set() or self.executor.is_done():
                                r_stopped = True
                                break
                            if r_line_start is None and chunk.strip():
                                r_line_start = now
                            if "\n" in chunk:
                                parsed = retry_parser.feed(chunk)
                                enqueue_parsed(parsed, now, r_line_start)
                                r_line_start = now if retry_parser.buffer.strip() else None
                            else:
                                retry_parser.feed(chunk)
                            if done_queued or n_cmds >= self.cfg.max_lines_per_turn:
                                r_stopped = True
                                break
                        else:
                            enqueue_parsed(retry_parser.flush(), self.clock.now(), r_line_start)
                    finally:
                        r_aclose = getattr(retry_stream, "aclose", None)
                        if r_stopped and r_aclose is not None:
                            try:
                                await r_aclose()
                            except Exception:
                                pass

            # Complete-response ablation: only dispatch AFTER entire LLM response finishes
            if self.cfg.dispatch_mode == "complete" and not epoch_cancel.is_set():
                done_stream_t = self.clock.now()
                for item, timing in buffered_for_complete:
                    timing.line_done_t = done_stream_t
                    prelim = asyncio.create_task(
                        self.gate.assess_preliminary(
                            item,
                            task=self.task,
                            frame=frame,
                            scene=plan_snapshot,
                            proprio=live_proprio,
                            epoch=epoch,
                        )
                    )
                    assessments.append(prelim)
                    cand_queue.put_nowait((item, timing, prelim))

            cand_queue.put_nowait(None)
            await disp_task
        finally:
            idle_task.cancel()
            if watch_task is not None:
                watch_task.cancel()
            for a in assessments:
                if not a.done():
                    a.cancel()
            aclose = getattr(stream, "aclose", None)
            if stopped_early and aclose is not None:
                try:
                    await aclose()
                except Exception:
                    pass
            await asyncio.gather(idle_task, *( [watch_task] if watch_task else [] ), *assessments, return_exceptions=True)

        pt = getattr(self.provider, "timing", None)
        emitted_content = "".join(raw_text_parts)
        if self.cfg.enable_history and user_msg is not None:
            assistant_text = emitted_content.strip() or "(no commands)"
            self._history.extend((user_msg, Message("assistant", assistant_text)))
        self._log(
            "turn_done",
            turn=turn,
            epoch=epoch,
            parsed=n_cmds,
            reasoning_chars=getattr(pt, "reasoning_chars", 0),
            content=emitted_content,
        )
        if n_cmds == 0:
            self.feedback.append("Last reply had no valid DSL commands. Reply with command lines ONLY.")

    async def _check_early_done(self, epoch: int) -> bool:
        if self.decider is None:
            return False
        f = self.ring.newest()
        if f is None:
            return False
        res = await self.decider.step_done(
            task=self.task,
            summary="everything requested by the task is complete",
            frame=f,
            scene=self.executor.live_scene(),
            epoch=epoch,
        )
        return res.verdict == "COMPLETE"

    async def run(self, task: str) -> RunResult:
        self.task = task
        self._history.clear()
        self._confirmed_turn_start = 0
        self._failed_queries.clear()
        self._last_turn_sig = ()
        self._no_gain_streak = 0
        self._wait_streak = 0
        self._pure_query_streak = 0
        self._initial_head_png = None
        self._finish_audit_calls = 0
        self._last_audit_step = -1
        t0 = self.clock.now()
        self._run_t0 = t0
        result = RunResult(status="max_turns")

        for turn in range(1, self.cfg.max_turns + 1):
            # Clear any unconsumed physical fault at turn boundary (for blocking baselines without replan_watch)
            _ = self.executor.pop_disturbance_fault()
            # Pick up any pending human instruction override if replan_watch was disabled (blocking baseline)
            pop_ov = getattr(self.executor, "pop_instruction_override", None)
            if pop_ov is not None:
                ov = pop_ov()
                if ov is not None:
                    new_task, inject_t = ov
                    self.task = new_task
                    self._failed_queries.clear()
                    self._last_turn_sig = ()
                    self._no_gain_streak = 0
                    self._wait_streak = 0
                    self._pure_query_streak = 0
                    self._had_fault_prev_turn = True
                    react_ms = round((self.clock.now() - inject_t) * 1000.0, 1)
                    if self._override_react_ms is None:
                        self._override_react_ms = react_ms
                    self.feedback.append(
                        f"HUMAN OVERRIDE: Task changed to '{new_task}'. Abandon previous target and execute the new goal."
                    )
                    self._log("instruction_override_turn_boundary", turn=turn, new_task=new_task, react_ms=react_ms)

            if self.executor.is_episode_end():
                result.status = "episode_end"
                break
            if self.executor.is_done():
                result.status = "budget"
                break
            if self.clock.now() - t0 > self.cfg.max_seconds:
                result.status = "timeout"
                break

            early_task: asyncio.Task | None = None
            if (
                self.cfg.enable_early_done
                and self._turn_mutated
                and not self._had_fault_prev_turn
                and self.decider is not None
            ):
                # Speculative overlap: start next planner turn behind hold gate while step_done judges frame
                self._hold = asyncio.Event()
                early_task = asyncio.create_task(self._check_early_done(self.epoch))

            self._turn_mutated = False
            self._turn_stage_completed = False
            self._turn_inspects = 0
            self._turn_inspects_refreshed = 0
            self._turn_fault_sigs = []
            self._done_summary = None
            changes0 = self.ring.changes

            turn_task = asyncio.create_task(self._run_turn(turn))
            if early_task is not None:
                try:
                    is_complete = await early_task
                except Exception:
                    is_complete = False
                if is_complete:
                    turn_task.cancel()
                    await asyncio.gather(turn_task, return_exceptions=True)
                    self._hold = None
                    self._early_done_hits += 1
                    result.status = "episode_end" if self.executor.is_episode_end() else "done"
                    result.summary = "verified complete by overlapped early_done"
                    result.turns = turn - 1
                    break
                self._hold.set()
                self._hold = None

            try:
                await turn_task
            except Exception as exc:
                result.status = "error"
                result.error = f"{type(exc).__name__}: {str(exc)[:300]}"
                result.turns = turn
                break

            self._stage_completed_prev_turn = (
                (self._turn_stage_completed or self._turn_inspects > 0) and not self._had_fault_prev_turn
            )
            self._consecutive_fault_turns = (self._consecutive_fault_turns + 1) if self._had_fault_prev_turn else 0
            result.turns = turn
            if self.executor.is_episode_end():
                result.status = "episode_end"
                break

            # Update repeat-streak stuck detector.
            # When enable_no_gain_guard=False (LIBERO/RoboSuite default), preserve legacy behavior verbatim.
            if self.cfg.enable_no_gain_guard and self._turn_inspects_refreshed > 0 and not self._turn_actions:
                self._repeat_streak = 0
                self._prev_actions = []
                self._fault_repeat_streak = 0
                self._prev_fault_sigs = []
            elif self._turn_actions:
                progressed = self.ring.changes > changes0
                if self._turn_actions == self._prev_actions and not progressed:
                    self._repeat_streak += 1
                else:
                    self._repeat_streak = 0
                self._prev_actions = list(self._turn_actions)
                self._fault_repeat_streak = 0
                self._prev_fault_sigs = []
                if self._repeat_streak >= 2:
                    result.status = "stuck"
                    result.error = f"repeated identical actions without progress: {self._turn_actions}"
                    break
            elif self.cfg.enable_no_gain_guard and self._turn_fault_sigs:
                progressed = self.ring.changes > changes0
                if self._turn_fault_sigs == self._prev_fault_sigs and not progressed:
                    self._fault_repeat_streak += 1
                else:
                    self._fault_repeat_streak = 0
                self._prev_fault_sigs = list(self._turn_fault_sigs)
                if self._fault_repeat_streak >= 2:
                    result.status = "stuck"
                    result.error = f"repeated identical zero-step faults without progress: {self._turn_fault_sigs}"
                    break

            # Optional no-gain repetition & extended-wait wake-up guard (controlled by BrainConfig.enable_no_gain_guard)
            if self.cfg.enable_no_gain_guard and self._turn_cmd_sigs:
                end_scene = self.executor.live_scene()
                end_vis_ids = frozenset(el.obj_id for el in end_scene.elements.values() if el.visible)
                end_proprio = self.executor.live_proprio()
                new_obj_ids = end_vis_ids - self._turn_start_vis_ids
                held_changed = self.held_ref != self._turn_start_held
                if self._turn_steps > 0 or new_obj_ids or held_changed:
                    self._readonly_zero_step_streak = 0
                    self._seen_readonly_since_step.clear()
                elif all(v in ("observe", "inspect") for v in self._turn_cmd_verbs):
                    self._readonly_zero_step_streak += 1
                    if self._readonly_zero_step_streak >= 2:
                        self._had_fault_prev_turn = True
                        self._consecutive_fault_turns = max(self._consecutive_fault_turns, self._readonly_zero_step_streak)
                        self.feedback.append(
                            f"{self._readonly_zero_step_streak} consecutive turns ran only observe/inspect (0 sim steps elapsed); "
                            "use wait <steps> to advance dynamic scenes or active demonstrations, or emit a physical action now."
                        )
                else:
                    self._readonly_zero_step_streak = 0

                if all(v == "query" for v in self._turn_cmd_verbs):
                    if not new_obj_ids and not held_changed:
                        self._pure_query_streak += 1
                        if self._pure_query_streak >= 2:
                            self._had_fault_prev_turn = True
                            self.feedback.append(
                                f"{self._pure_query_streak} consecutive query turns added 0 new objects; "
                                "stop querying and act on existing refs or direct XYZ coordinates."
                            )
                    else:
                        self._pure_query_streak = 0
                else:
                    self._pure_query_streak = 0

                if all(v == "wait" for v in self._turn_cmd_verbs):
                    if not new_obj_ids and not held_changed:
                        self._wait_streak += 1
                        if self._wait_streak >= 3:
                            self._had_fault_prev_turn = True
                            self.feedback.append(
                                f"Waited {self._wait_streak} consecutive turns with no new scene refs; "
                                "inspect the image carefully and act if the target/opponent item is already visible."
                            )
                    else:
                        self._wait_streak = 0
                else:
                    self._wait_streak = 0
                    sig = tuple(self._turn_cmd_sigs)
                    query_only_no_new = all(v == "query" for v in self._turn_cmd_verbs) and not new_obj_ids
                    tiny_move_noop = False
                    if (
                        all(v in ("move", "reach") for v in self._turn_cmd_verbs)
                        and self._turn_steps <= 2
                        and self._turn_start_proprio is not None
                        and end_proprio is not None
                    ):
                        p0 = self._turn_start_proprio.eef_pos
                        p1 = end_proprio.eef_pos
                        d_eef = ((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2) ** 0.5
                        if d_eef < 0.005:
                            tiny_move_noop = True
                    no_gain = (self._had_fault_prev_turn or query_only_no_new or tiny_move_noop) and (not held_changed) and (not new_obj_ids)
                    if sig == self._last_turn_sig and no_gain:
                        self._no_gain_streak += 1
                        self._had_fault_prev_turn = True
                        self.feedback.append(
                            f"Repeated command {sig[0]!r} produced no progress (streak={self._no_gain_streak}); "
                            "stop repeating it and try a DIFFERENT action, target, or pose."
                        )
                        if self._no_gain_streak >= 3:
                            result.status = "stuck"
                            result.error = f"repeated no-gain actions: {list(sig)}"
                            break
                    else:
                        self._no_gain_streak = 0
                    self._last_turn_sig = sig

            # Verify claimed `done`
            if self._done_summary is not None:
                if self.executor.is_episode_end():
                    result.status = "episode_end"
                    result.summary = self._done_summary
                    break
                if self.cfg.verify_done and self.decider is not None:
                    f = self.ring.newest()
                    if f is not None:
                        v = await self.decider.step_done(
                            task=self.task,
                            summary=self._done_summary,
                            frame=f,
                            scene=self.executor.live_scene(),
                            epoch=self.epoch,
                        )
                        if v.verdict == "INCOMPLETE" and turn < self.cfg.max_turns:
                            self._had_fault_prev_turn = True
                            self.feedback.append(
                                f"Verifier rejected done ({v.reason}). Inspect the current scene and finish the task."
                            )
                            continue
                if (
                    self.cfg.enable_finish_audit
                    and self._finish_audit_calls < self.cfg.finish_audit_max_calls
                    and turn < self.cfg.max_turns
                ):
                    f_audit = self.ring.newest()
                    p_audit = self.executor.live_proprio()
                    cur_step = p_audit.sim_step if p_audit is not None else -2
                    if f_audit is not None and cur_step != self._last_audit_step:
                        self._finish_audit_calls += 1
                        self._last_audit_step = cur_step
                        sc_audit = self.executor.live_scene()
                        det_instr = str(getattr(self.executor, "detailed_instruction", "") or "")
                        status_fn = getattr(self.executor, "status_note", None)
                        status_str = str(status_fn() or "") if callable(status_fn) else ""
                        proprio_str = (
                            f"eef=({p_audit.eef_pos[0]:.3f},{p_audit.eef_pos[1]:.3f},{p_audit.eef_pos[2]:.3f}) "
                            f"grip_w={p_audit.gripper_width:.4f}m cmd={p_audit.gripper_cmd:+.1f} step={p_audit.sim_step}"
                            + (f" | {status_str}" if status_str else "")
                            if p_audit is not None
                            else (status_str or "unknown")
                        )
                        audit_res = await run_finish_audit(
                            self.provider,
                            task=self.task,
                            detailed_instruction=det_instr,
                            summary=self._done_summary,
                            initial_head_png=self._initial_head_png,
                            live_head_png=f_audit.agentview_png,
                            live_wrist_png=f_audit.wrist_png,
                            scene_text="\n".join(sc_audit.lines()) or "(empty)",
                            proprio_text=proprio_str,
                            sim_step=cur_step,
                            thinking_mode=self.cfg.finish_audit_thinking,
                            max_tokens=self._max_tokens_for_thinking(self.cfg.finish_audit_thinking),
                        )
                        self._log(
                            "finish_audit",
                            turn=turn,
                            call=self._finish_audit_calls,
                            passed=audit_res.passed,
                            confidence=audit_res.confidence,
                            failed_clauses=list(audit_res.failed_clauses),
                            evidence=audit_res.visual_evidence[:240],
                            fix_plan=audit_res.fix_plan[:240],
                            error=audit_res.error,
                        )
                        if not audit_res.passed:
                            self._had_fault_prev_turn = True
                            fb_msg = audit_res.to_feedback()
                            self.confirmed.append(f"finish_audit #{self._finish_audit_calls} (REJECTED)")
                            self.feedback.append(fb_msg)
                            continue
                result.status = "done"
                result.summary = self._done_summary
                break

        if self.executor.is_episode_end() and result.status not in ("done", "error"):
            result.status = "episode_end"
        result.commands_parsed = self._commands_parsed
        result.commands_dispatched = self._commands_dispatched
        result.commands_rebound = self._commands_rebound
        result.commands_invalidated = self._commands_invalidated
        result.safety_denials = self._safety_denials
        result.midstream_preemptions = self._midstream_preemptions
        result.early_done_hits = self._early_done_hits
        result.vla_skill_calls = self._vla_skill_calls
        result.vla_skill_steps = self._vla_skill_steps
        result.override_react_ms = self._override_react_ms
        result.ttfm_ms = self._ttfm_ms
        result.wall_s = round(self.clock.now() - t0, 3)
        result.idle_wait_s = round(self._idle_wait_s, 3)
        result.timings = list(self.timings)
        p = self.executor.live_proprio()
        result.sim_steps = p.sim_step if p is not None else 0
        self._log("run_done", status=result.status, turns=result.turns, ttfm_ms=result.ttfm_ms, wall_s=result.wall_s)
        return result
