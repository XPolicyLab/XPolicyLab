"""RoboDojo client: manage the observation clock and filter only executed controls."""

from collections import Counter, deque
from contextlib import contextmanager
import inspect
import json
import os
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import yaml
from XPolicyLab.utils.process_data import decode_image_bit
from XPolicyLab.utils.action_chunks import validate_action_batch
from .control import ENV_FROM_HEAD_CAMERA, control_chunk, validate_replan_steps
from .x5_control import IKGuard, solve_forward_x5_ik
from ...processing.history import VisualMemoryBuffer, VisualMemoryConfig

def guard_enabled():
    value = os.getenv("HWM0_IK_GUARD")
    if value is not None:
        if value not in ("0", "1"):
            raise ValueError("HWM0_IK_GUARD must be 0 or 1")
        return value == "1"
    value = yaml.safe_load((Path(__file__).resolve().parents[3] / "deploy.yml").read_text())["ik_guard"]
    if not isinstance(value, bool):
        raise ValueError("ik_guard must be a boolean")
    return value


@contextmanager
def guarded_solver(env, guard, counts):
    if guard is None:
        yield
        return
    manager = env.robot_manager
    arms = [r for r in manager.robot_list if r.type == "target"]
    if len(arms) != 2 or {r.arm_name for r in arms} != {"left_arm", "right_arm"} or any(
        r.robot_name != "x5"
        or r.ee_link_name != "link6"
        or tuple(manager.ik_solver[r.robot_name].tool_frames) != ("link6",)
        or not np.allclose(manager.ik_solver[r.robot_name].frame_bias, 0)
        for r in arms
    ):
        raise ValueError("Expected two X5 link6 targets")
    original = vars(manager).get("solve_ik")

    def solve(*, target_pose, env_idx, robot):
        q = manager.get_joint(robot, env_idx_list=[env_idx])[env_idx]
        result = solve_forward_x5_ik(
            manager,
            robot,
            q,
            target_pose,
            max_delta=0.5,
            interpolation_count=env.obs_manager.collect_interval,
        )
        goal, reason = guard.filter_result(q, result)
        if reason is not None:
            counts[env_idx][robot.arm_name] += 1
        return {"status": "Success", "joint_value": goal.tolist()}

    manager.solve_ik = solve
    try:
        yield
    finally:
        if original is None:
            del manager.solve_ik
        else:
            manager.solve_ik = original


def _run(env, client, batch):
    metadata = client.call(func_name="reset")
    replan_steps = validate_replan_steps(metadata["replan_steps"])
    debug = type(env).__module__ == "XPolicyLab.utils.debug_env_client" or (
        type(env).__module__ == "__main__" and Path(inspect.getfile(type(env))).name == "debug_env_client.py"
    )
    guard = IKGuard() if guard_enabled() else None
    counts, buffers = {}, {}
    cfg = VisualMemoryConfig(
        enabled=True, source_fps=25, image_preprocessing="aspect_pad_resize_v1", use_all_history_frames=True
    )
    if not debug and env.obs_manager.collect_freq != 25:
        raise ValueError("Expected 25 Hz RoboDojo control")
    print(f"[HWM0] ik_guard={guard is not None}, simulator={not debug}", flush=True)
    with guarded_solver(env, None if debug else guard, counts):
        ticks = {}
        cache = {}
        episode_keys = {}
        generation = Counter()
        while not env.is_episode_end():
            indices = list(env.get_running_env_idx_list()) if batch else [0]
            if not indices:
                break
            observations = env.get_obs_batch(indices) if batch else [env.get_obs()]
            needed = []
            for i, obs in zip(indices, observations, strict=True):
                frame = env.take_action_cnt[i] if not debug else ticks.get(i, -1) + 1
                layout = 0 if debug else env.env_seeds[i]
                if i not in buffers or frame <= ticks.get(i, -1) or layout != episode_keys.get(i):
                    generation[i] += 1
                    episode_keys[i] = layout
                    buffers[i] = VisualMemoryBuffer(cfg)
                    counts[i] = Counter()
                    cache.pop(i, None)
                ticks[i] = frame
                head = next(obs["vision"][k] for k in ("cam_head", "head_camera") if k in obs["vision"])[
                    "color"
                ]
                if not isinstance(head, np.ndarray) or head.ndim != 3:
                    head = decode_image_bit(head)
                buffers[i].add(frame, head)
                if not cache.get(i):
                    obs.update(buffers[i].sample(frame))
                    obs["memory_time_offsets_seconds"] = [s / 25 for s in obs["memory_frame_offsets"]]
                    needed.append(obs)
            if needed:
                keys = [int(obs["env_idx"]) for obs in needed]
                raw_chunks = client.call(func_name="infer_context", obs=needed)
                chunks = [control_chunk(raw, ENV_FROM_HEAD_CAMERA, replan_steps) for raw in raw_chunks]
                # v4.6 can leave env.action_type at its joint default even when
                # native execution dispatches from the EE keys in the command.
                schema = SimpleNamespace(action_type="ee", robot_action_dim_info=env.robot_action_dim_info)
                validate_action_batch(chunks, len(keys), schema)
                for i, chunk in zip(keys, chunks, strict=True):
                    cache[i] = deque(chunk)
            commands = []
            for i in indices:
                action = cache[i].popleft()
                if guard is not None:
                    action = guard.correct_command(i, generation[i], ticks[i], action)
                commands.append(action)
            if batch:
                env.take_action_batch(commands, indices)
            else:
                env.take_action(commands[0])
    print(
        "[HWM0] "
        + json.dumps(
            dict(
                ik_guard=guard is not None,
                ik_rejections=counts,
                layouts=None if debug else dict(env.current_env_seed_map),
            )
        ),
        flush=True,
    )


def eval_one_episode(TASK_ENV, model_client):
    _run(TASK_ENV, model_client, False)


def eval_one_episode_batch(TASK_ENV, model_client):
    _run(TASK_ENV, model_client, True)
