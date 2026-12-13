"""TVWLA v6.5 StateGraph node handlers and conditional routing topology.

    CalibCheck -> Perceive -> TaskDecompose -> SkillPlan -> ExecuteMonitor -> VerifyEffect
    VerifyEffect: SUCCESS   -> update memory -> next subgoal (SkillPlan / Perceive) or TaskEndCheck
                  PARTIAL   -> LocalCorrect (bounded) -> ExecuteMonitor / Perceive
                  UNCERTAIN -> Reobserve (bounded)    -> VerifyEffect
                  FAILURE   -> SafeRetract -> RSIReflect -> Perceive (re-observe, re-plan) [-> TriggerORL]
    TriggerORL is unreachable in competition mode (frozen system, no cross-episode learning).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from tvwla.config import TVWLAConfig
from tvwla.ipc.protocol import IPCBus
from tvwla.orchestrator.skill_planner import SkillPlanner
from tvwla.orchestrator.state_graph import END, StateGraph
from tvwla.orchestrator.task_decomposer import TaskDecomposer
from tvwla.orchestrator.verify import EffectVerifier, VerifyInputs, task_end_check
from tvwla.schemas.ipc import ExecutionEvent, ExecutionStatus, FailureType, SkillCommand
from tvwla.schemas.memory import FailureRecord
from tvwla.schemas.state import FailedAttempt, HarnessState, SkillDecision, VerifyRecord
from tvwla.sim.env import RobotInterface
from tvwla.tactile.descriptor import TactileDescriptorExtractor
from tvwla.tactile.episode_buffer import EpisodeBuffer
from tvwla.tools.atomic_skills import AtomicSkillLibrary, SkillContext
from tvwla.tools.auto_calib import AutoCalibTool
from tvwla.tools.online_orl import OnlineORLTool
from tvwla.tools.perceive import PerceiveTool

_RSI_FAILURE_TYPES = {
    "MISS_GRASP", "SLIP_DROP", "TIMEOUT", "COLLISION", "IK_INFEASIBLE", "CONTACT_ANOMALY",
    "VERIFY_FAILED", "PLACE_MISS", "PRECONDITION", "UNCERTAIN",
}
_GRASP_CANON = {"grasp", "regrasp"}
# Pour keeps holding the container (never releases it in trajectory); only place/release/insert release!
_RELEASE_CANON = {"place", "release", "insert"}


class TVWLAGraphNodes:
    """Encapsulates all TVWLA v6.5 StateGraph nodes with strict tool boundaries."""

    def __init__(
        self,
        cfg: TVWLAConfig,
        robot: RobotInterface,
        ipc_bus: IPCBus,
        calib_tool: AutoCalibTool,
        perceive_tool: PerceiveTool,
        skill_lib: AtomicSkillLibrary,
        skill_planner: SkillPlanner,
        orl_tool: OnlineORLTool,
        episode_buffer: EpisodeBuffer,
        verifier: Optional[EffectVerifier] = None,
        decomposer: Optional[TaskDecomposer] = None,
        trace_committer: Optional[Any] = None,
    ) -> None:
        self.cfg = cfg
        self.robot = robot
        self.ipc = ipc_bus
        self.calib_tool = calib_tool
        self.perceive_tool = perceive_tool
        self.skill_lib = skill_lib
        self.skill_planner = skill_planner
        self.orl_tool = orl_tool
        self.episode_buffer = episode_buffer
        self.verifier = verifier or EffectVerifier(cfg.verify)
        self.decomposer = decomposer or TaskDecomposer()
        self.trace_committer = trace_committer
        self.last_orl_metrics: Dict[str, float] = {}
        self._last_event: Optional[ExecutionEvent] = None
        self._last_tcp: Optional[np.ndarray] = None
        self._pre_tcp_pos: Optional[np.ndarray] = None
        self._pre_tcp_rot: Optional[np.ndarray] = None
        self._pending_cmd_id: Optional[int] = None
        self._tactile = TactileDescriptorExtractor()

    # ------------------------------------------------------------------ helpers
    def _fk(self):
        fb = self.robot.get_feedback()
        p, R = self.robot.harness.fk(fb.q)
        return fb, p, R

    def _contact_force(self) -> float:
        fb = self.robot.get_feedback()
        self._tactile.reset()
        return float(self._tactile.extract(fb.tactile).normal_force_total)

    def _settle(self, seconds: float) -> None:
        """Hold the current posture so the scene can come to rest before re-observation."""
        dt = 1.0 / max(float(self.cfg.fast_loop.servo_hz), 50.0)
        from tvwla.schemas.robot import ControlOutput

        for _ in range(max(1, int(seconds / dt))):
            fb = self.robot.get_feedback()
            self.robot.apply_control(
                ControlOutput(q_des=fb.q.copy(), dq_des=np.zeros_like(fb.q), grip_des=float(fb.grip_pos), force_des=0.1),
                dt,
            )

    def _ctx(self, state: HarnessState, p_cur: np.ndarray, R_cur: np.ndarray) -> SkillContext:
        home_p, home_R = self.robot.harness.fk(self.robot.harness.home_q)
        obj = state.active_object()
        bimanual = sum(1 for f in self.cfg.embodiment.active_hands if f) >= 2
        other_arm_free = (state.memory.held_by_left is None) or (state.memory.held_by_right is None)
        return SkillContext(
            p_cur=p_cur,
            R_cur=R_cur,
            o_grasp=state.o_grasp,
            holding=state.picked_up,
            held_object_id=state.memory.held_by_right or state.memory.held_by_left,
            object_id=state.active_object_id,
            bimanual=bimanual,
            other_arm_free=other_arm_free,
            home_p=home_p,
            home_R=home_R,
            held_object_pos=obj.position if (obj is not None and obj.is_held()) else None,
            extras={"place_target": state.place_target},
        )

    async def _run(self, cmd: SkillCommand) -> ExecutionEvent:
        self.ipc.send_command(cmd)
        return await self.ipc.wait_for_event(cmd.cmd_id, timeout_s=cmd.timeout_s + 2.0)

    def _bind_active(self, state: HarnessState) -> None:
        sg = state.memory.current_subgoal()
        if sg is not None:
            sg.status = "active"
            state.active_subgoal_id = sg.subgoal_id
            if sg.target_object and sg.target_object in state.memory.objects:
                state.active_object_id = sg.target_object
        if state.active_object_id not in state.memory.objects and state.memory.objects:
            state.active_object_id = next(iter(state.memory.objects))
        obj = state.active_object()
        if obj is not None:
            state.o_grasp = obj.o_grasp
            state.picked_up = obj.is_held()

    # ------------------------------------------------------------------ calibration
    def calib_check(self, state: HarnessState) -> HarnessState:
        state.node_history.append("CalibCheck")
        mean_mm, needs_calib = self.calib_tool.check_residual()
        state.calib_residual_mm = mean_mm
        state.calib_ok = not needs_calib
        if needs_calib and state.calib_attempts >= self.cfg.orchestrator.max_calib_attempts:
            state.execution_status = "HARD_STOP"
            state.failure_reason = f"Calibration failed to converge after {state.calib_attempts} attempts ({mean_mm:.2f} mm)"
        return state

    def auto_calib(self, state: HarnessState) -> HarnessState:
        state.node_history.append("AutoCalib")
        state.calib_attempts += 1
        ok, rmse_mm = self.calib_tool.run_auto_calib(n_poses=self.cfg.orchestrator.auto_calib_poses)
        state.calib_residual_mm = rmse_mm
        state.calib_ok = ok
        if not ok:
            state.execution_status = "HARD_STOP"
            state.failure_reason = f"AutoCalib SVD RMSE {rmse_mm:.2f} mm >= {self.cfg.orchestrator.auto_calib_target_mm:.2f} mm"
        return state

    # ------------------------------------------------------------------ perception & memory
    def perceive(self, state: HarnessState) -> HarnessState:
        state.node_history.append("Perceive")
        detections = self.perceive_tool.observe_scene(state.task_prompt)
        if self.cfg.ablation.episode_memory:
            state.memory.observe(detections, t=float(state.memory.step), camera="head")
        else:
            # A2-style ablation: single-object blackboard only (memory rebuilt from the latest view)
            held = {oid: e for oid, e in state.memory.objects.items() if e.is_held()}
            state.memory.objects = held
            state.memory.observe(detections, camera="head", full_view=False)
        if not state.memory.initial_robot_pose:
            state.memory.initial_robot_pose = [float(x) for x in self.robot.get_feedback().q]
        self._bind_active(state)
        if state.o_grasp is None and detections:
            state.o_grasp = detections[0][1]
        return state

    def task_decompose(self, state: HarnessState) -> HarnessState:
        state.node_history.append("TaskDecompose")
        mem = state.memory
        if not mem.pending_subgoals and not mem.completed_subgoals:
            mem.set_subgoals(self.decomposer.decompose(state))
        self._bind_active(state)
        return state

    def skill_plan(self, state: HarnessState) -> HarnessState:
        state.node_history.append("SkillPlan")
        _, p, R = self._fk()
        decision = self.skill_planner.plan(state, self._ctx(state, p, R))
        state.active_skill = decision.model_dump()
        return state

    # ------------------------------------------------------------------ execution
    async def execute_monitor(self, state: HarnessState) -> HarnessState:
        state.node_history.append("ExecuteMonitor")
        if state.o_grasp is None or state.active_skill is None:
            state.execution_status = "HARD_STOP"
            state.failure_reason = "Missing o_grasp or active_skill before ExecuteMonitor"
            return state

        name = state.active_skill["skill_name"]
        params: Dict[str, Any] = dict(state.active_skill.get("params", {}))
        fb, p_cur, R_cur = self._fk()
        ctx = self._ctx(state, p_cur, R_cur)

        # Hard precondition gate: e.g. never place without a held object
        pc = self.skill_lib.check_preconditions(name, ctx, params)
        if not pc.ok:
            state.execution_status = "SOFT_FAIL"
            state.last_failure_type = "PRECONDITION"
            state.failure_reason = f"Precondition violated: {pc.reason}"
            state.last_event_metrics = {"failed_phase": "precondition"}
            self._last_event = ExecutionEvent(cmd_id=-1, status=ExecutionStatus.SOFT_FAIL, failure_type=FailureType.PRECONDITION, message=state.failure_reason)
            return state

        obj = state.active_object()
        state.pre_action_obj_pos = list(obj.position) if obj is not None else list(state.o_grasp.p_obj)
        self._pre_tcp_pos = p_cur.copy()
        self._pre_tcp_rot = R_cur.copy()
        skill, merged = self.skill_lib.resolve(name, params)
        enable_ppo = self.cfg.residual_ppo.enabled and self.cfg.ablation.residual_ppo
        state.execution_status = "RUNNING"
        extra_metrics: Dict[str, Any] = {}
        defer_commit = self.trace_committer is not None

        try:
            if skill.name == "grasp" and self.cfg.ablation.wrist_alignment:
                # Three-level control: far geometric approach -> near wrist re-localisation -> contact residual
                cmd_a = self.skill_lib.build_command(name, params, p_cur, R_cur, state.o_grasp, enable_ppo, ctx=ctx, segment="approach")
                ev_a = await self._run(cmd_a)
                if ev_a.status != ExecutionStatus.SUCCESS:
                    self._apply_event(state, ev_a, extra_metrics)
                    return state
                p_prior = np.asarray(cmd_a.skill_params.get("p_obj", state.o_grasp.p_obj), dtype=np.float64)
                p_ref, shift = self.perceive_tool.wrist_refine(p_prior)
                exec_params = dict(params)
                exec_params["p_obj"] = [float(x) for x in p_ref]
                extra_metrics["wrist_shift_mm"] = round(shift * 1000.0, 2)
                fb, p_cur, R_cur = self._fk()
                ctx.p_cur, ctx.R_cur = p_cur, R_cur
                cmd = self.skill_lib.build_command(name, exec_params, p_cur, R_cur, state.o_grasp, enable_ppo, ctx=ctx, segment="contact")
            else:
                cmd = self.skill_lib.build_command(name, params, p_cur, R_cur, state.o_grasp, enable_ppo, ctx=ctx)
        except Exception as exc:
            state.execution_status = "SOFT_FAIL"
            state.last_failure_type = "PRECONDITION"
            state.failure_reason = f"Skill parameterization error for '{name}': {exc}"
            state.last_event_metrics = {"failed_phase": "precondition"}
            self._last_event = ExecutionEvent(cmd_id=-1, status=ExecutionStatus.SOFT_FAIL, failure_type=FailureType.PRECONDITION, message=state.failure_reason)
            return state

        if defer_commit and cmd.enable_ppo_residual:
            from dataclasses import replace

            cmd = replace(cmd, defer_trace_commit=True)
            self._pending_cmd_id = cmd.cmd_id
        else:
            self._pending_cmd_id = None

        ev = await self._run(cmd)
        self._apply_event(state, ev, extra_metrics)
        return state

    def _apply_event(self, state: HarnessState, ev: ExecutionEvent, extra: Dict[str, Any]) -> None:
        self._last_event = ev
        state.execution_status = ev.status.value  # type: ignore[assignment]
        state.last_peak_surprise = ev.peak_surprise
        state.last_event_trace_path = ev.episode_trace_path
        state.last_event_metrics = {**ev.metrics, **extra}
        state.orl_episodes_buffered = self.episode_buffer.pending_count
        if ev.status == ExecutionStatus.SUCCESS:
            state.failure_reason = None
            state.last_failure_type = None
        else:
            state.failure_reason = ev.message
            state.last_failure_type = ev.failure_type.value

    # ------------------------------------------------------------------ verification
    def verify_effect(self, state: HarnessState) -> HarnessState:
        state.node_history.append("VerifyEffect")
        if state.active_skill is None:
            return state
        name = state.active_skill["skill_name"]
        params = dict(state.active_skill.get("params", {}))
        ev = self._last_event or ExecutionEvent(cmd_id=-1, status=ExecutionStatus(state.execution_status if state.execution_status in ("SUCCESS", "SOFT_FAIL", "HARD_STOP") else "SOFT_FAIL"))

        if not (self.cfg.verify.enabled and self.cfg.ablation.verify_effect):
            rec = VerifyRecord(skill_name=name, outcome="SUCCESS" if ev.status == ExecutionStatus.SUCCESS else "FAILURE", reason="verification disabled (ablation)")
        else:
            _, p_tcp, R_tcp = self._fk()
            home_p, _ = self.robot.harness.fk(self.robot.harness.home_q)
            pre = np.asarray(state.pre_action_obj_pos, dtype=np.float64) if state.pre_action_obj_pos is not None else None
            inp = VerifyInputs(
                skill_name=name,
                postcondition=self.skill_lib.postconditions(name, params),
                event=ev,
                pre_obj_pos=pre,
                tcp_pos=p_tcp,
                observe=self.perceive_tool.reobserve_position,
                settle=self._settle,
                contact_force_n=self._contact_force(),
                home_pos=home_p,
                object_height_m=float(state.o_grasp.dims[2]) if state.o_grasp else 0.04,
                pre_tcp_pos=self._pre_tcp_pos,
                pre_tcp_rot=self._pre_tcp_rot,
                tcp_rot=R_tcp,
                peak_contact_force_n=float(ev.metrics.get("peak_normal_force_n", 0.0)),
                max_tilt_rad=float(ev.metrics.get("max_tilt_rad", 0.0)),
            )
            rec = self.verifier.verify(inp, object_id=state.active_object_id)
        state.last_verify = rec
        state.verify_history.append(rec)

        # P1-12: Commit deferred RL trace ONLY AFTER VerifyEffect determines physical outcome!
        if self._pending_cmd_id is not None and self.trace_committer is not None and rec.outcome != "UNCERTAIN":
            saved_path = self.trace_committer(self._pending_cmd_id, rec.outcome)
            if saved_path is not None:
                state.last_event_trace_path = saved_path
            state.orl_episodes_buffered = self.episode_buffer.pending_count
            self._pending_cmd_id = None

        self._apply_verify(state, rec, name, params)
        return state

    def _apply_verify(self, state: HarnessState, rec: VerifyRecord, name: str, params: Dict[str, Any]) -> None:
        skill, merged = self.skill_lib.resolve(name, params)
        oid = state.active_object_id
        mem = state.memory
        arm = (state.active_skill or {}).get("arm", "auto")
        obs = rec.evidence.get("obs")
        if rec.outcome == "SUCCESS":
            state.execution_status = "SUCCESS"
            state.reobserve_count = 0
            is_prep = self.skill_lib.is_preparatory(name, params)
            state.last_skill_was_prep = is_prep
            # P1-03: Always refresh active object's position in EpisodeMemory after a verified move/align/grasp!
            if oid in mem.objects:
                entry = mem.objects[oid]
                if obs is not None:
                    entry.o_grasp = entry.o_grasp.model_copy(update={"p_obj": [float(x) for x in obs]})
                    entry.last_seen_step = mem.step
                elif entry.is_held() or skill.name in ("align", "pull", "slide", "rotate", "tilt", "pour"):
                    _, p_now, _ = self._fk()
                    entry.o_grasp = entry.o_grasp.model_copy(update={"p_obj": [float(x) for x in p_now]})
                    entry.last_seen_step = mem.step
                state.sync_legacy_views()
            if is_prep:
                state.prep_steps += 1
                return
            if skill.name in _GRASP_CANON:
                mem.set_held(oid, arm if arm in ("left", "right") else "auto")
                state.picked_up = True
            elif skill.name in _RELEASE_CANON:
                mem.release(oid, new_pos=obs, placed=True)
                state.picked_up = False
            sg = state.active_subgoal()
            if sg is not None and self._satisfies(sg.skill_hint, skill.name):
                mem.complete_subgoal(sg.subgoal_id)
                state.local_fix_count = 0
                state.active_subgoal_id = None
                self._bind_active(state)
        elif rec.outcome == "FAILURE":
            state.execution_status = "SOFT_FAIL"
            if state.last_failure_type is None:
                state.last_failure_type = "PLACE_MISS" if skill.name in _RELEASE_CANON else "VERIFY_FAILED"
            state.failure_reason = state.failure_reason or f"VerifyEffect: {rec.reason}"
            if skill.name in _RELEASE_CANON and obs is not None and mem.holder_of(oid) is not None and rec.evidence.get("released"):
                mem.release(oid, new_pos=obs, placed=False)
                state.picked_up = False
        state.last_skill_was_prep = False if rec.outcome != "SUCCESS" else state.last_skill_was_prep

    @staticmethod
    def _satisfies(hint: str, canon: str) -> bool:
        if hint == "grasp":
            return canon in _GRASP_CANON
        if hint == "place":
            return canon in ("place", "release")
        return hint == canon

    def local_correct(self, state: HarnessState) -> HarnessState:
        """Bounded local fix for PARTIAL outcomes (no full RSI cycle)."""
        state.node_history.append("LocalCorrect")
        state.local_fix_count += 1
        rec = state.last_verify
        name = (state.active_skill or {}).get("skill_name", "")
        params = dict((state.active_skill or {}).get("params", {}))
        skill, merged = self.skill_lib.resolve(name, params) if name else (None, {})
        state.local_route = "replan"
        if skill is not None and skill.name in _GRASP_CANON:
            # Contact but object not following -> release in place and regrasp slightly deeper / firmer
            fix = dict(merged)
            off = list(fix.get("offset", [0.0, 0.0, 0.0]))
            off[2] = float(off[2]) - 0.005
            fix["offset"] = off
            fix["f_nom"] = float(min(0.85, float(fix.get("f_nom", 0.48)) + 0.1))
            fix["release_first"] = True
            state.active_skill = SkillDecision(
                skill_name="regrasp", params=fix, rationale=f"LocalCorrect after PARTIAL: {rec.reason if rec else ''}",
                object_id=state.active_object_id, subgoal_id=state.active_subgoal_id,
            ).model_dump()
            state.local_route = "execute"
        elif skill is not None and skill.name in _RELEASE_CANON:
            # Released near (not inside) the target: object is free again -> re-grasp and place again
            obs = rec.evidence.get("obs") if rec else None
            state.memory.release(state.active_object_id, new_pos=obs, placed=False)
            state.picked_up = False
        return state

    def reobserve(self, state: HarnessState) -> HarnessState:
        state.node_history.append("Reobserve")
        state.reobserve_count += 1
        self._settle(0.1)
        detections = self.perceive_tool.observe_scene(state.task_prompt)
        state.memory.observe(detections, camera="head", full_view=True)
        obj = state.active_object()
        if obj is not None:
            state.o_grasp = obj.o_grasp
        return state

    # ------------------------------------------------------------------ recovery
    async def safe_retract(self, state: HarnessState) -> HarnessState:
        state.node_history.append("SafeRetract")
        # Finalize any still-pending deferred trace as verified failure before retracting
        if self._pending_cmd_id is not None and self.trace_committer is not None:
            saved_path = self.trace_committer(self._pending_cmd_id, "FAILURE")
            if saved_path is not None:
                state.last_event_trace_path = saved_path
            state.orl_episodes_buffered = self.episode_buffer.pending_count
            self._pending_cmd_id = None
        fb, p_cur, R_cur = self._fk()
        home_p, home_R = self.robot.harness.fk(self.robot.harness.home_q)
        cmd = self.skill_lib.build_safe_retract(p_cur, R_cur, home_p, home_R)
        ev = await self._run(cmd)
        if ev.status == ExecutionStatus.HARD_STOP:
            state.execution_status = "HARD_STOP"
            state.failure_reason = f"SafeRetract interrupted: {ev.message}"
        # Retract opens the gripper: anything held is released (position re-perceived later)
        for oid in (state.memory.held_by_left, state.memory.held_by_right):
            if oid is not None:
                state.memory.release(oid, placed=False)
        state.picked_up = False
        return state

    def rsi_reflect(self, state: HarnessState) -> HarnessState:
        state.node_history.append("RSIReflect")
        ft_raw = state.last_failure_type or "MISS_GRASP"
        ft_norm = ft_raw if ft_raw in _RSI_FAILURE_TYPES else "MISS_GRASP"
        phase = str(state.last_event_metrics.get("failed_phase", "unknown"))
        if state.active_skill is not None:
            name = state.active_skill["skill_name"]
            params = state.active_skill.get("params", {})
            sig = FailureRecord.signature(name, params)
            state.tried_skills.append(
                FailedAttempt(
                    skill_name=name,
                    params=params,
                    failure_type=ft_norm,  # type: ignore[arg-type]
                    peak_surprise=state.last_peak_surprise,
                    message=state.failure_reason or "",
                    object_id=state.active_object_id,
                    phase=phase,
                    params_signature=sig,
                )
            )
            state.memory.record_failure(
                FailureRecord(
                    object_id=state.active_object_id, phase=phase, skill_name=name, params_signature=sig,
                    params={k: v for k, v in params.items() if isinstance(v, (int, float, str, bool, list))},
                    failure_type=ft_norm, reason=state.failure_reason or "", peak_surprise=state.last_peak_surprise,
                )
            )
        sg = state.active_subgoal()
        if sg is not None:
            sg.attempts += 1
        state.retry_count += 1
        state.local_fix_count = 0
        state.reobserve_count = 0
        state.orl_episodes_buffered = self.episode_buffer.pending_count
        return state

    def trigger_orl(self, state: HarnessState) -> HarnessState:
        state.node_history.append("TriggerORL")
        if not self.cfg.online_learning_allowed:
            self.last_orl_metrics = {"skipped": 1.0, "competition_frozen": 1.0}
            return state
        self.last_orl_metrics = self.orl_tool.trigger_ppo_update(min_episodes=self.cfg.residual_ppo.min_episodes_to_update)
        state.orl_episodes_buffered = self.episode_buffer.pending_count
        if "skipped" not in self.last_orl_metrics:
            state.orl_updates_completed += 1
        return state

    async def task_end(self, state: HarnessState) -> HarnessState:
        state.node_history.append("TaskEndCheck")
        _, p_tcp, R_tcp = self._fk()
        home_p, home_R = self.robot.harness.fk(self.robot.harness.home_q)
        require_home = self.cfg.verify.require_home_at_end
        at_home = float(np.linalg.norm(p_tcp - home_p)) < 0.03
        if require_home and not at_home and not state.memory.anything_held():
            ctx = self._ctx(state, p_tcp, R_tcp)
            cmd = self.skill_lib.build_command("return_home", {}, p_tcp, R_tcp, state.o_grasp, False, ctx=ctx)  # type: ignore[arg-type]
            ev = await self._run(cmd)
            if ev.status == ExecutionStatus.HARD_STOP:
                state.execution_status = "HARD_STOP"
                state.failure_reason = f"ReturnHome interrupted: {ev.message}"
                return state
            _, p_tcp, _ = self._fk()
            at_home = float(np.linalg.norm(p_tcp - home_p)) < 0.03
        rec = task_end_check(state, at_home=at_home, require_home=require_home, place_radius_m=self.cfg.verify.place_radius_m)
        state.verify_history.append(rec)
        state.last_verify = rec
        state.task_complete = rec.outcome == "SUCCESS"
        if rec.outcome == "SUCCESS":
            state.execution_status = "SUCCESS"
        else:
            state.execution_status = "SOFT_FAIL"
            state.failure_reason = rec.reason
        return state

    def emergency_halt(self, state: HarnessState) -> HarnessState:
        state.node_history.append("EmergencyHalt")
        if self._pending_cmd_id is not None and self.trace_committer is not None:
            self.trace_committer(self._pending_cmd_id, "FAILURE")
            state.orl_episodes_buffered = self.episode_buffer.pending_count
            self._pending_cmd_id = None
        state.execution_status = "HARD_STOP"
        if not state.failure_reason:
            state.failure_reason = f"Circuit breaker tripped (retry_count={state.retry_count}/{state.max_retries})"
        return state


def build_tvwla_state_graph(nodes: TVWLAGraphNodes, cfg: TVWLAConfig) -> StateGraph[HarnessState]:
    """Assemble the complete TVWLA v6.5 directed StateGraph with verification and safe circuit breakers."""

    def route_after_calib_check(s: HarnessState) -> str:
        if s.execution_status == "HARD_STOP":
            return "halt"
        return "perceive" if s.calib_ok else "auto_calib"

    def route_after_auto_calib(s: HarnessState) -> str:
        return "calib_check" if s.calib_ok else "halt"

    def route_after_execute(s: HarnessState) -> str:
        return "halt" if s.execution_status == "HARD_STOP" else "verify"

    def route_after_verify(s: HarnessState) -> str:
        if s.execution_status == "HARD_STOP":
            return "halt"
        rec = s.last_verify
        outcome = rec.outcome if rec is not None else ("SUCCESS" if s.execution_status == "SUCCESS" else "FAILURE")
        if outcome == "SUCCESS":
            if s.last_skill_was_prep:
                return "halt" if s.prep_steps > cfg.orchestrator.max_prep_steps else "reperceive"
            if s.memory.all_subgoals_done():
                return "end_check"
            return "next_plan" if s.picked_up else "next_perceive"
        if outcome == "PARTIAL":
            return "local_fix" if s.local_fix_count < cfg.verify.max_local_corrections else "retract"
        if outcome == "UNCERTAIN":
            return "reobserve" if s.reobserve_count < cfg.verify.max_reobserve else "retract"
        return "retract"

    def route_after_local_fix(s: HarnessState) -> str:
        return "execute" if s.local_route == "execute" else "replan"

    def route_after_retract(s: HarnessState) -> str:
        return "halt" if s.execution_status == "HARD_STOP" else "reflect"

    def route_after_reflect(s: HarnessState) -> str:
        if s.retry_count >= s.max_retries or not cfg.ablation.rsi:
            return "halt"
        if (
            cfg.online_learning_allowed
            and cfg.residual_ppo.enabled
            and s.orl_episodes_buffered >= cfg.residual_ppo.min_episodes_to_update
        ):
            return "orl"
        return "retry"

    def route_after_end(s: HarnessState) -> str:
        if s.execution_status == "HARD_STOP":
            return "halt"
        return "done" if s.memory.all_subgoals_done() else "continue"

    graph = StateGraph[HarnessState]()
    graph.add_node("CalibCheck", nodes.calib_check)
    graph.add_node("AutoCalib", nodes.auto_calib)
    graph.add_node("Perceive", nodes.perceive)
    graph.add_node("TaskDecompose", nodes.task_decompose)
    graph.add_node("SkillPlan", nodes.skill_plan)
    graph.add_node("ExecuteMonitor", nodes.execute_monitor)
    graph.add_node("VerifyEffect", nodes.verify_effect)
    graph.add_node("LocalCorrect", nodes.local_correct)
    graph.add_node("Reobserve", nodes.reobserve)
    graph.add_node("SafeRetract", nodes.safe_retract)
    graph.add_node("RSIReflect", nodes.rsi_reflect)
    graph.add_node("TriggerORL", nodes.trigger_orl)
    graph.add_node("TaskEndCheck", nodes.task_end)
    graph.add_node("EmergencyHalt", nodes.emergency_halt)

    graph.set_entry_point("CalibCheck")
    graph.add_conditional_edges(
        "CalibCheck", route_after_calib_check,
        {"perceive": "Perceive", "auto_calib": "AutoCalib", "halt": "EmergencyHalt"},
    )
    graph.add_conditional_edges("AutoCalib", route_after_auto_calib, {"calib_check": "CalibCheck", "halt": "EmergencyHalt"})
    graph.add_edge("Perceive", "TaskDecompose")
    graph.add_edge("TaskDecompose", "SkillPlan")
    graph.add_edge("SkillPlan", "ExecuteMonitor")
    graph.add_conditional_edges("ExecuteMonitor", route_after_execute, {"verify": "VerifyEffect", "halt": "EmergencyHalt"})
    graph.add_conditional_edges(
        "VerifyEffect", route_after_verify,
        {
            "next_plan": "SkillPlan",
            "next_perceive": "Perceive",
            "reperceive": "Perceive",
            "end_check": "TaskEndCheck",
            "local_fix": "LocalCorrect",
            "reobserve": "Reobserve",
            "retract": "SafeRetract",
            "halt": "EmergencyHalt",
        },
    )
    graph.add_conditional_edges("LocalCorrect", route_after_local_fix, {"execute": "ExecuteMonitor", "replan": "Perceive"})
    graph.add_edge("Reobserve", "VerifyEffect")
    graph.add_conditional_edges("SafeRetract", route_after_retract, {"reflect": "RSIReflect", "halt": "EmergencyHalt"})
    graph.add_conditional_edges(
        "RSIReflect", route_after_reflect,
        {"retry": "Perceive", "orl": "TriggerORL", "halt": "EmergencyHalt"},
    )
    graph.add_edge("TriggerORL", "Perceive")
    graph.add_conditional_edges("TaskEndCheck", route_after_end, {"done": END, "continue": "SkillPlan", "halt": "EmergencyHalt"})
    graph.add_edge("EmergencyHalt", END)
    return graph
