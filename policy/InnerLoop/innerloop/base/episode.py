# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/runtime/episode.py.
# Changes: the task text is the evaluator's own (innerloop.base.task_text: the instruction and the official task
# description of the observation; Q0-Preview's task_reference.json and task cards are not used);
# the episode writes the InnerLoop record (DESIGN section 6: episode.json, rounds/NNN/execution.json) and starts
# the planner process itself; images are saved as JPEG only (no .rgb.npy copies); the end of an episode is
# classified as finish / end_attempt / budget / error; budgets default to 60 rounds and 90 minutes; each plan's
# execution record carries the gripper gap and possession measured from the wrist images; while a planning
# request is open the episode answers the planner's dry-run checks (check_NN.json -> check_NN.answer.json) and
# executes single groups asked from the planner's code (exec_NN.json -> exec_NN.answer.json), publishing a snapshot
# observation after each so that the code can go on from what happened; a platform whose evaluator supplies no description gives
# the episode its own brief (robotwin/brief.py).
"""Policy-side planning lifecycle. File IPC stays entirely on the policy host."""

from __future__ import annotations

import io
import json
import time
import uuid
from pathlib import Path

import numpy as np

from .controller.executor import Ended, Executor, Replan, StepBudgetExhausted, StopExecution
from .io_utils import atomic, json_default, read_json
from .protocol import MAX_GROUPS, ContractError, validate_decision, validate_plan
from .records import EpisodeRecord
from .task_text import official_description, task_text
from .termination import validate_termination

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
#: How Q0's stop reasons map onto the record's end modes.
END_MODES = {
    "abandoned": "end_attempt",
    "planning_round_limit": "budget",
    "episode_wall_limit": "budget",
    "task_control_step_limit": "budget",
    "client_closed": "finish",
    "planner_token_budget": "budget",
}


class Deadline(StopExecution):
    pass


def answer_checks(folder: Path, dry_run, trace=lambda event: None) -> int:
    """Answer the planner's dry-run checks waiting in an observation folder: every ``check_NN.json`` (a plan)
    without a ``check_NN.answer.json`` is planned by ``dry_run`` and answered. Returns how many were answered."""
    answered = 0
    for query in sorted(Path(folder).glob("check_[0-9][0-9].json")):
        answer = query.with_name(query.stem + ".answer.json")
        if answer.exists():
            continue
        plan = read_json(query)
        if plan is None:
            continue  # still being written
        started = time.monotonic()
        try:
            result = dry_run(plan)
        except (ContractError, ValueError, TypeError, KeyError) as exc:
            result = {"ok": False, "reason": "invalid plan: " + str(exc)[:500]}
        except StopExecution:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed check must not end the episode
            result = {"ok": False, "reason": f"check failed: {type(exc).__name__}: {exc}"[:500]}
        result["planning_seconds"] = round(time.monotonic() - started, 3)
        atomic(answer, result)
        trace({"event": "dry_run", "query": query.name, "ok": result.get("ok"), "reason": result.get("reason"),
               "total_steps": result.get("total_steps"), "planning_seconds": result["planning_seconds"]})
        answered += 1
    return answered


def encode_jpeg(rgb, quality=95) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.asarray(rgb)[..., :3].astype("uint8")).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def publish_manifest(folder: Path, request: dict, obs: dict, cameras=CAMERAS) -> dict:
    """The observation's manifest; ``cameras`` are the platform's (RoboDojo's three by default)."""
    import hashlib

    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    files = {"state": {"name": "observation.json", "sha256": digest(folder / "observation.json")}}
    for camera in cameras:
        path = folder / (camera + ".jpg")
        if not path.is_file() or path.stat().st_size < 20:
            raise RuntimeError("Missing observation image: " + camera)
        files[camera] = {"name": path.name, "sha256": digest(path), "bytes": path.stat().st_size}
    value = {k: request[k] for k in ("run_id", "request_id", "observation_id", "kind")}
    value.update(sim_time_s=obs["sim_time_s"], cameras=list(cameras), files=files)
    atomic(folder / "manifest.json", value)
    return value


class Episode:
    def __init__(self, backend, root, config, planner_launcher=None, brief=None):
        self.b, self.root = backend, Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.run_id = uuid.uuid4().hex
        self.task = str(config.get("task_name") or "")
        self.config = dict(config)
        self.started = time.monotonic()
        self.started_unix = time.time()
        self.wall_limit = float(config.get("wall_seconds", 5400))
        self.turn_limit = float(config.get("turn_seconds", 900))
        self.check_limit = float(config.get("checkpoint_seconds", 60))
        self.max_plans = int(config.get("max_plans", 60))
        self.counter = self.plan_no = 0
        self.rounds_answered = 0
        self.last_sim = self.b.sim_time()
        self.last_wall = time.monotonic()
        self.last_env_step = self.b.steps
        self.notice = ("Fresh observation is authoritative. commanded_* gripper fields echo commands; "
                       "measured_gap_mm and possession are measured from each wrist image.")
        #: The episode's control steps so far, by kind (sums of each plan's plan_step_cost).
        self.step_use = {"motion": 0, "motion_added_by_duration_s": 0, "waits": 0, "convergence": 0,
                         "gripper_and_settling": 0, "in_interrupted_plans": 0}
        instruction = str(self.b.raw.get("instruction", ""))
        # The task text: the official description the evaluator sent with the observation, word for word; a
        # platform whose evaluator sends none passes its own general statement (robotwin/brief.py, robovolo/brief.py).
        self.brief = dict(brief) if brief is not None else task_text(official_description(self.b.raw))
        self.log = (self.root / "execution.jsonl").open("a", buffering=1)
        self.executor = Executor(self.b, self.trace, self.check_deadline)
        self.record = EpisodeRecord(self.root, config=self.config, instruction=instruction, brief=self.brief,
                                    budgets={"max_plans": self.max_plans, "wall_seconds": self.wall_limit,
                                             "turn_seconds": self.turn_limit, "checkpoint_seconds": self.check_limit,
                                             "control_step_limit": self.b.max_control_steps, "max_groups": MAX_GROUPS})
        self.record.start()
        self.b.on_step_acknowledged = self.record_progress
        self.record_progress()
        self.planner = planner_launcher(self.root) if planner_launcher is not None else None

    def trace(self, event):
        self.log.write(json.dumps({"run_id": self.run_id, "time": time.time(), **event}, default=json_default) + "\n")

    def record_progress(self):
        progress = {"run_id": self.run_id, "updated_unix": time.time(), "phase": self.b.step_phase, **self.b.budget_state()}
        if self.b.steps % 25 == 0:
            atomic(self.root / "PROGRESS.json", progress)

    def remaining(self):
        return self.wall_limit - (time.monotonic() - self.started)

    def check_deadline(self):
        if self.b.ended():
            raise Ended()
        if self.b.remaining_steps() == 0:
            raise StepBudgetExhausted("task_control_step_limit")
        if self.remaining() <= 0:
            raise Deadline("episode_wall_limit")
        if (self.root / "STOP").exists():
            raise Deadline("external_stop")
        if self.planner is not None and self.planner.poll() is not None and not (self.root / "END.json").exists():
            raise Deadline("planner_exited")

    def _grippers_measured(self):
        """Each arm's measured gap and possession at the end of a plan (the next observation shows the same)."""
        measure = getattr(self.b, "measured_grippers", None)
        if measure is None:
            return None
        return {a: {k: v.get(k) for k in ("measured_gap_mm", "fingers_at_command", "possession")}
                for a, v in measure().items()}

    def publish(self, kind, within=None, **extra):
        """Write an observation folder. A planning or checkpoint observation opens a request (READY.json);
        ``within`` (an open request) makes it a snapshot of that request: same files, no new request."""
        self.check_deadline()
        obs, vision = self.b.observation()
        if self.executor.last_feedback is not None:
            # Measured diagnostics only; never a possession or official-success verdict.
            obs["last_execution"] = self.executor.last_feedback
        now = time.monotonic()
        obs.update(delta_sim_time_s=obs["sim_time_s"] - self.last_sim, delta_wall_time_s=now - self.last_wall,
                   delta_control_steps=obs["control_steps_used"] - self.last_env_step,
                   wall_seconds_remaining=max(0, self.remaining()),
                   planning_rounds_remaining=max(0, self.max_plans - self.plan_no),
                   task_description=self.brief["text"], state_notice=self.notice, control_step_use=dict(self.step_use))
        self.last_sim, self.last_wall, self.last_env_step = obs["sim_time_s"], now, obs["control_steps_used"]
        obs_id = f"obs_{self.counter:05d}"
        obs.update(observation_id=obs_id, run_id=self.run_id, capture_unix_s=time.time(), observation_kind=kind)
        self.counter += 1
        folder = self.root / "observations" / obs_id
        folder.mkdir(parents=True)
        cameras = tuple(vision)  # the platform's cameras, in its order (RoboDojo: head, left wrist, right wrist)
        for camera in cameras:
            (folder / (camera + ".jpg")).write_bytes(encode_jpeg(vision[camera]["color"]))
        atomic(folder / "observation.json", obs)
        seconds = min(self.remaining(), self.check_limit if kind == "checkpoint" else self.turn_limit)
        # The task's name never reaches the planner process: requests carry only attribution and timing.
        if within is not None:
            req = {"run_id": self.run_id, "observation_id": obs_id, "request_id": within["request_id"],
                   "kind": kind, "round": self.plan_no + 1, "deadline": within["deadline"], **extra}
        else:
            req = {"run_id": self.run_id, "observation_id": obs_id, "request_id": uuid.uuid4().hex,
                   "kind": kind, "round": self.plan_no + 1, "deadline": time.time() + seconds, **extra}
        atomic(folder / "request.json", req)
        publish_manifest(folder, req, obs, cameras)
        if within is None:
            atomic(self.root / "READY.json", req)
        self.trace({"event": "observation", **req})
        return folder, req

    def _account(self, outcome):
        """Add the last executed plan's control steps to the episode's tally by kind."""
        cost = (self.executor.last_feedback or {}).get("plan_step_cost") or {}
        for key in ("motion", "motion_added_by_duration_s", "waits", "convergence", "gripper_and_settling"):
            self.step_use[key] += int(cost.get(key, 0))
        if outcome == "REPLAN":
            self.step_use["in_interrupted_plans"] += int(cost.get("executed", 0))

    def _execution_record(self, outcome, rejection, steps_before, **extra):
        return {"outcome": outcome, "rejection": rejection,
                "feedback": self.executor.last_feedback if outcome else None,
                "steps_before": steps_before, "steps_after": self.b.steps,
                "gripper_commands": self.b.gripper_commands(), "held_width_mm": dict(self.b.held_width_mm),
                "grippers_measured": self._grippers_measured(), **extra}

    def answer_execs(self, folder, req) -> int:
        """Execute the single groups the planner's code asked for while its planning request is open: every
        ``exec_NN.json`` without an answer is validated, executed, recorded in the round's execution record, and
        answered with the outcome, the feedback and the id of a snapshot observation taken afterwards."""
        answered = 0
        for query in sorted(Path(folder).glob("exec_[0-9][0-9].json")):
            answer = query.with_name(query.stem + ".answer.json")
            if answer.exists():
                continue
            plan = read_json(query)
            if plan is None:
                continue  # still being written
            steps_before = self.b.steps
            outcome, rejection = None, None
            try:
                if not isinstance(plan, dict) or not isinstance(plan.get("groups"), list) or len(plan["groups"]) != 1:
                    raise ContractError("execution from code takes one group at a time")
                validate_plan(plan)
                self.trace({"event": "plan", "plan_number": self.plan_no, "payload": plan, "source": "code"})
                outcome = self.executor.execute(plan, None)
                self._account(outcome)
            except (ContractError, Replan) as exc:
                rejection = str(exc)
                self.trace({"event": "plan_rejected", "reason": rejection, "source": "code"})
            self.record.execution(self.plan_no + 1, self._execution_record(outcome, rejection, steps_before, source="code"))
            self.notice = ("A group was executed from your code in this round" + (
                ": " + (rejection or self.executor.last_replan or "interrupted") if outcome != "COMPLETE" else "")
                + ". This observation was taken when it ended.")
            result = {"ok": outcome == "COMPLETE", "outcome": outcome or "REJECTED",
                      "reason": rejection or (self.executor.last_replan if outcome == "REPLAN" else None),
                      "feedback": self.executor.last_feedback if outcome else None, "observation_id": None,
                      **self.b.budget_state()}
            try:
                _, snapshot = self.publish("snapshot", within=req)
                result["observation_id"] = snapshot["observation_id"]
            except StopExecution:
                # The episode is ending (steps or time ran out): answer first, then let it end.
                result["reason"] = (result["reason"] or "") + " (the episode is ending: no further observation)"
                atomic(answer, result)
                raise
            atomic(answer, result)
            answered += 1
        return answered

    def request(self, kind, **extra):
        folder, req = self.publish(kind, **extra)
        while time.time() < req["deadline"]:
            self.check_deadline()
            if kind == "plan":
                answer_checks(folder, self.executor.dry_run, self.trace)
                self.answer_execs(folder, req)
            reply = read_json(folder / "reply.json")
            if reply:
                if all(reply.get(k) == req[k] for k in ("run_id", "request_id", "observation_id")):
                    self.trace({"event": "reply_accepted", "request_id": req["request_id"], "kind": kind})
                    return reply.get("payload")
                self.trace({"event": "stale_reply_rejected", "request_id": req["request_id"]})
                raise ContractError("reply attribution mismatch")
            time.sleep(0.1)
        self.trace({"event": "planning_window_elapsed", "request_id": req["request_id"]})
        if kind == "checkpoint":
            return {"decision": "REPLAN", "reason": "checkpoint timeout; pending group discarded"}
        return {"tool": "harness_replan", "reason": "planning_observation_wait_limit"}

    def checkpoint(self, index, group, remaining):
        # No action/physics step while waiting: images are from the final acknowledged action.
        self.notice = "First group finished. Review its visible outcome before releasing the pending second group."
        try:
            reply = self.request("checkpoint", plan_group_index=index, completed_group=group,
                                 expectation=group["expectation"], remaining_groups=remaining)
            if isinstance(reply, dict) and reply.get("tool") == "harness_stop":
                raise Deadline(str(reply.get("reason", "harness_stop")))
            verdict = validate_decision(reply)
        except (ContractError, TypeError, KeyError) as exc:
            self.trace({"event": "checkpoint_rejected", "reason": str(exc)})
            verdict = {"decision": "REPLAN", "reason": ("invalid checkpoint reply: " + str(exc))[:300]}
        self.record.checkpoint(self.plan_no + 1, index, verdict)
        return verdict

    def run(self):
        reason = "planning_round_limit"
        no_progress_windows = 0
        try:
            for plan_no in range(self.max_plans):
                self.plan_no = plan_no
                self.check_deadline()
                round_start = steps_before = self.b.steps
                outcome, rejection = None, None
                try:
                    reply = self.request("plan")
                    steps_before = self.b.steps  # groups executed from code in this round have their own records
                    self.rounds_answered = plan_no + 1
                    if isinstance(reply, dict) and reply.get("tool") == "harness_stop":
                        reason = reply.get("reason", "harness_stop")
                        break
                    if isinstance(reply, dict) and reply.get("tool") == "harness_replan":
                        self.notice = "No motion executed. Replan from the current observation: " + str(reply.get("reason"))
                        rejection = str(reply.get("reason"))
                    else:
                        if isinstance(reply, dict) and reply.get("tool") == "end_attempt":
                            try:
                                validate_termination({k: v for k, v in reply.items() if k != "tool"}, {})
                            except ValueError as exc:
                                raise ContractError(str(exc)) from exc
                            reason = "abandoned"
                            self.record.execution(plan_no + 1, {"end_attempt": reply})
                            break
                        validate_plan(reply)
                        self.trace({"event": "plan", "plan_number": plan_no, "payload": reply})
                        outcome = self.executor.execute(reply, self.checkpoint)
                        self._account(outcome)
                        self.notice = ("Action interrupted: " + self.executor.last_replan + ". Recompute from current images and robot state."
                                       if outcome == "REPLAN" else "Previous action plan finished; verify results from this fresh observation.")
                except (ContractError, Replan) as exc:
                    self.notice = "Plan rejected: " + str(exc) + ". Use current observations; old targets will not resume."
                    self.trace({"event": "plan_rejected", "reason": str(exc)})
                    rejection = str(exc)
                self.record.execution(plan_no + 1, self._execution_record(outcome, rejection, steps_before))
                if self.b.steps > round_start:
                    no_progress_windows = 0
                else:
                    no_progress_windows += 1
                    self.trace({"event": "planning_no_progress", "plan_number": plan_no, "control_steps": self.b.steps,
                                "consecutive_windows": no_progress_windows})
        except StepBudgetExhausted:
            reason = "task_control_step_limit"
        except Ended:
            reason = "client_closed"
        except Deadline as exc:
            reason = str(exc)
        except BaseException as exc:
            reason = "policy_error"
            self.b.fail(exc)
            raise
        finally:
            self.write_end(reason, final=False)
            try:
                if reason != "policy_error":
                    self.hold_until_closed()
            finally:
                self.write_end(reason, final=True)
                self.b.on_step_acknowledged = lambda: None
                self.log.close()

    def write_end(self, reason, final):
        atomic(self.root / "END.json", {"run_id": self.run_id, "reason": reason, "final": final,
                                        "control_steps": self.b.steps, **self.b.budget_state(),
                                        "groups_completed": self.executor.group_count,
                                        "wall_seconds": time.monotonic() - self.started,
                                        "official_result": "not available to policy"})
        mode = END_MODES.get(reason, "error")
        # The client ends the episode right after taking its last allowed action, before that action is
        # acknowledged here: count the actions delivered, not only the acknowledged steps.
        if reason == "client_closed" and (self.b.remaining_steps() == 0
                                          or self.b.actions_sent >= self.b.max_control_steps):
            mode = "budget"
        self.record.finish(end=mode, reason=reason, final=final, control_steps=self.b.steps,
                           planning_rounds=self.rounds_answered, wall_seconds=time.monotonic() - self.started,
                           actions_sent=self.b.actions_sent)

    def hold_until_closed(self):
        try:
            self.b.step_phase = "post_planning_hold"
            while not self.b.ended() and self.b.remaining_steps() > 0:
                joints = self.b.joints()
                try:
                    self.b.step(joints, self.b.gripper_commands())
                except Replan as exc:
                    # The hold must never leave the evaluator without actions (it would wait until its timeout):
                    # a measured position the limits refuse is held at the nearest legal one.
                    limits = getattr(self.b, "joint_limits", None)
                    if limits is None:
                        raise
                    self.trace({"event": "hold_refused", "reason": str(exc)})
                    legal = {a: np.clip(np.asarray(joints[a], float), limits[a].bounds[:, 0], limits[a].bounds[:, 1])
                             for a in joints}
                    self.b.step(legal, self.b.gripper_commands())
        except (Ended, StepBudgetExhausted):
            pass
