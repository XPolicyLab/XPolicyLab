"""REAL_RSI laptop episode loop, adapted from the EEF inspect runner."""
from __future__ import annotations

import os
from typing import Any

from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect import deploy as inspect_deploy
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.policy import (
    CapabilityFailure, InfrastructureFailure, JointAgentPolicy, validate_rgb_only_depth,
)
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.probe import probe_joint_directions
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.trace import (
    env_step, frame_ranges, measured_flange_poses, named_state, video_frame_counts,
)
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.types import Observation
from XPolicyLab.utils.live_frames import LiveFrameRecorder

PROPRIOCEPTION_KEYS = tuple(
    f"{arm}_{field}"
    for arm in ("left", "right")
    for field in ("arm_joint_state", "ee_joint_state", "ee_pose")
)


def _observation(task_env, step):
    raw = task_env.get_obs()
    cameras = raw.get("vision") or {}
    images = {
        name: inspect_deploy._camera_color_rgb(cameras[name]["color"])
        for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
        if isinstance(cameras.get(name), dict) and "color" in cameras[name]
    }
    state = raw.get("state") or {}
    proprioception = {
        key: state[key]
        for key in PROPRIOCEPTION_KEYS
        if key in state
    }
    task = getattr(task_env, "task_name", None)
    return Observation(
        images=images,
        state=proprioception,
        instruction=raw.get("instruction") or raw.get("instructions") or getattr(task_env, "instruction", None),
        step=step,
        remaining_steps=inspect_deploy._remaining_env_steps(task_env),
        extra={"task": task.strip()} if isinstance(task, str) and task.strip() else {},
    )


def run_laptop_episode(task_env, policy_factory):
    env = dict(os.environ)
    trace_dir = env.get("L4_INSPECT_TRACE_DIR")
    if not trace_dir:
        print(
            "[L4 inspect] L4_INSPECT_TRACE_DIR is unset; transcript is not archived "
            "for this episode",
            flush=True,
        )
    policy: JointAgentPolicy | None = None
    policy_step = 0
    stopped = False
    termination_reason: str | None = None
    failure_kind: str | None = None
    infrastructure_error: InfrastructureFailure | None = None
    turns: list[dict[str, Any]] = []
    instruction: str | None = None
    recorder: LiveFrameRecorder | None = None

    def flush_transcript() -> None:
        """Publish the transcript mid-episode so the console can follow along.

        Without this the file appears only in the `finally` block, and a running
        job has nothing structured on disk to read. A flush that fails must not
        end an episode that is otherwise fine.
        """
        if not trace_dir:
            return
        try:
            inspect_deploy._write_transcript(
                policy,
                task_env,
                env,
                termination_reason=None,
                failure_kind=None,
                instruction=instruction,
                turns=turns,
                in_progress=True,
            )
        except (Exception, InfrastructureFailure) as error:
            print(f"[L4 inspect] transcript flush failed: {error}", flush=True)

    try:
        validate_rgb_only_depth(env)
        action_spec = inspect_deploy._debug_action_spec()
        if env.get("L4_INSPECT_EMBODIMENT_PROBE") == "1":
            report = probe_joint_directions(task_env, delta_rad=0.05)
            report["embodiment_docs"] = action_spec.docs
            path = inspect_deploy._write_probe_report(report, task_env, env)
            termination_reason = "embodiment_probe"
            failure_kind = "diagnostic"
            stopped = True
            print(f"[L4 inspect] embodiment probe written to {path}", flush=True)
            return
        policy = policy_factory(action_spec=action_spec, env=env, task_env=task_env)
        while not task_env.is_episode_end():
            observation_frame_start = video_frame_counts(task_env)
            observation = _observation(task_env, policy_step)
            observation_frame_end = video_frame_counts(task_env)
            instruction = observation.instruction
            if policy_step == 0:
                policy.prepare(observation)
                recorder = inspect_deploy._live_frame_recorder(trace_dir, env, policy)
            if recorder is not None:
                recorder.record(observation.images, step=policy_step)
            transcript_before = (
                len(policy.transcript())
                if hasattr(policy, "transcript") and policy.transcript() is not None
                else 0
            )
            observation_record = {
                "env_step": env_step(task_env),
                "state": named_state(action_spec.labels, observation.state),
                "flange": measured_flange_poses(observation.state),
                "cameras": frame_ranges(
                    observation_frame_start,
                    observation_frame_end,
                    include_frame=True,
                ),
            }
            try:
                chunk = policy.act(observation)
            except (Exception, InfrastructureFailure) as error:
                calls = (
                    policy.transcript()[transcript_before:]
                    if hasattr(policy, "transcript") and policy.transcript() is not None
                    else []
                )
                turns.append(
                    {
                        "policy_step": policy_step,
                        "observation": observation_record,
                        "llm_calls": calls,
                        "decision": None,
                        "execution": None,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                raise
            policy_step += 1
            calls = (
                policy.transcript()[transcript_before:]
                if hasattr(policy, "transcript") and policy.transcript() is not None
                else []
            )
            execution_frame_start = video_frame_counts(task_env)
            env_step_start = env_step(task_env)
            played = 0
            episode_end_mid_chunk = False
            for action in chunk.actions:
                task_env.take_action(dict(action.data))
                played += 1
                # RoboDojo appends the official mp4 only inside get_obs. Flush
                # after every waypoint so interpolated motion is visible.
                executed = _observation(task_env, observation.step)
                if recorder is not None:
                    recorder.record(executed.images, step=observation.step)
                if action.meta.get("request_stop"):
                    stopped = True
                    reason = action.meta.get("stop_reason")
                    termination_reason = str(reason)
                    print(
                        f"[L4 inspect] policy {reason}: {action.meta.get('stop_detail')}",
                        flush=True,
                    )
                    break
                if task_env.is_episode_end():
                    episode_end_mid_chunk = played < len(chunk.actions)
                    break
            policy.confirm_executed(played)
            execution_frame_end = video_frame_counts(task_env)
            decision = dict(chunk.meta.get("trace") or {})
            turns.append(
                {
                    "policy_step": observation.step,
                    "observation": observation_record,
                    "llm_calls": calls,
                    "decision": decision,
                    "execution": {
                        "env_step_start": env_step_start,
                        "env_step_end": env_step(task_env),
                        "planned_waypoints": int(
                            decision.get("planned_waypoints", len(chunk.actions))
                        ),
                        "executed_waypoints": played,
                        "stopped_early": played < len(chunk.actions),
                        "episode_end_mid_chunk": episode_end_mid_chunk,
                        "cameras": frame_ranges(
                            execution_frame_start,
                            execution_frame_end,
                        ),
                    },
                }
            )
            flush_transcript()
            if stopped:
                break
    except CapabilityFailure as error:
        print(f"[L4 inspect] {error}", flush=True)
        failure_kind = "capability"
        termination_reason = "policy_error"
        stopped = True
    except InfrastructureFailure as error:
        infrastructure_error = error
    except Exception as error:
        # The message can come from an SDK that echoes the request, so it goes
        # through the same redaction the transcript uses before being surfaced.
        detail = inspect_deploy._sanitize_for_transcript(str(error), inspect_deploy._transcript_secrets(env))
        infrastructure_error = InfrastructureFailure(
            f"unexpected infrastructure failure: {type(error).__name__}: {detail}"
        )
    finally:
        finalize_error: BaseException | None = None
        try:
            if infrastructure_error is None:
                if stopped or not task_env.is_episode_end():
                    inspect_deploy._mark_incomplete_episode_failed(task_env)
            if trace_dir:
                inspect_deploy._write_transcript(
                    policy,
                    task_env,
                    env,
                    termination_reason=termination_reason,
                    failure_kind=(
                        "infrastructure"
                        if infrastructure_error is not None
                        else failure_kind
                    ),
                    error_message=(
                        str(infrastructure_error) if infrastructure_error is not None else None
                    ),
                    instruction=instruction,
                    turns=turns,
                )
            if infrastructure_error is None and policy is not None:
                print(f"[L4 inspect] {policy.calls} llm calls", flush=True)
        # InfrastructureFailure is not an Exception, and a finalization step must
        # not be able to escape and replace the error the episode already carries.
        except (Exception, InfrastructureFailure) as error:
            finalize_error = error
            print(f"[L4 inspect] finalize error: {error}", flush=True)
    if infrastructure_error is not None:
        raise infrastructure_error
    if finalize_error is not None:
        if isinstance(finalize_error, InfrastructureFailure):
            raise finalize_error
        detail = inspect_deploy._sanitize_for_transcript(str(finalize_error), inspect_deploy._transcript_secrets(env))
        raise InfrastructureFailure(
            "failed to finalize the episode: "
            f"{type(finalize_error).__name__}: {detail}"
        )
