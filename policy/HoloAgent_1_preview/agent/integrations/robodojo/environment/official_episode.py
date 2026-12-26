"""Attach the shared episode service to a single room owned by the RoboDojo SDK."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import time
from uuid import uuid4

import numpy as np

from XPolicyLab.policy.HoloAgent_1_preview.agent.artifacts.store import ArtifactStore
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.contracts import EpisodeInfo, NativeCommand, RequestRejected, StepReceipt
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.main_thread import NativeOwner
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.routes import build_router
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.service import EnvironmentService
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.hosting import HttpServer, create_app

from .adapter import Adapter
from .geometry import CAMERA_ALIASES
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.snapshots import CameraFrame, CapturedHistoryFrame


class OfficialEpisodeAdapter(Adapter):
    """The SDK alone owns reset, terminal reward, videos and native teardown."""

    def __init__(self, env, output: Path, episode_id: str):
        if env.num_envs != 1 or list(env.get_running_env_idx_list()) != [0]:
            raise ValueError("An official callback requires exactly one active room")
        seed = env.current_env_seed_map[0]
        layout = env.seed_manager.seed_info[seed]["scene_layout"]
        super().__init__(env, output, layout, episode_id=episode_id, owns_native=False,
                         depth_enabled=False, calibration_enabled=False)

    def start(self):
        obs = self._observation()
        extra = obs.get('extra_info')
        instruction = obs.get('instruction')
        detail = extra.get('detailed_instruction') if isinstance(extra, dict) else None
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError('Missing nonempty official obs.instruction')
        if not isinstance(detail, str) or not detail.strip():
            raise ValueError('Missing nonempty official obs.extra_info.detailed_instruction')
        self.instruction = instruction
        self.task_requirements = detail
        return super().start(reset=False)

    def _episode_instruction(self) -> str:
        return self.instruction

    def _record_step_video(self, receipt) -> None:
        """The official SDK streams video from get_obs_batch."""

    def finish(self, reason: str, status: str | None = None) -> dict:
        if not self.sealed:
            self.sealed = True
            self.stop_reason = reason
            self.finish_request = {"reason": reason, "status": status}
        return self.outcome()


class OfficialHybridAdapter(OfficialEpisodeAdapter):
    def __init__(self, env, output: Path, episode_id: str):
        super().__init__(env, output, episode_id)
        from XPolicyLab.policy.HWM0.hwm.processing.history import VisualMemoryBuffer, VisualMemoryConfig
        from XPolicyLab.policy.HWM0.hwm.runtime.robodojo.client import guard_enabled, IKGuard

        if env.obs_manager.collect_freq != 25 or self.steps != 0:
            raise ValueError('HWM0 needs an official episode starting at tick zero at 25 Hz')
        self.memory = VisualMemoryBuffer(VisualMemoryConfig(enabled=True, source_fps=25,
            image_preprocessing='aspect_pad_resize_v1', use_all_history_frames=True))
        self.description.metadata['hwm0_native_capture'] = True
        self.description.metadata['hwm0_pr286_controls'] = True
        self._hwm_guard = IKGuard() if guard_enabled() else None
        if self._hwm_guard is not None:
            solver = env.robot_manager.ik_solver['x5']
            if (any(robot.ee_link_name != 'link6' for robot in self.robots.values())
                    or tuple(solver.tool_frames) != ('link6',) or not np.allclose(solver.frame_bias, 0)):
                raise ValueError('PR #286 control requires native X5 link6 targets without frame bias')
        self.description.action_binding = 'robodojo_hwm0_native'
        self._sample_tick = None

    def _observation(self):
        tick = (self.steps, self.ended)
        if self._sample_tick != tick:
            raw = super()._observation()
            head = next(raw['vision'][name]['color'] for name in CAMERA_ALIASES['head'] if name in raw['vision'])
            self.memory.add(self.steps, head[..., :3])
            self._raw, self._sample_tick = raw, tick
        return self._raw

    def _step(self, commands):
        self._observation()
        super()._step(commands)

    def _guarded_joint_action(self, action: dict) -> tuple[dict, dict]:
        from XPolicyLab.policy.HWM0.hwm.runtime.robodojo.x5_control import solve_forward_x5_ik

        manager = self.env.robot_manager
        joints, rejections = {}, {}
        for side, robot in self.robots.items():
            current = manager.get_joint(robot, env_idx_list=[self.slot])[self.slot]
            result = solve_forward_x5_ik(manager, robot, current, action[f'{side}_ee_pose'],
                max_delta=0.5, interpolation_count=self.env.obs_manager.collect_interval)
            target, reason = self._hwm_guard.filter_result(current, result)
            if reason is not None:
                rejections[robot.arm_name] = 1
            joints[manager.process_name(robot.arm_name)] = target.tolist()
            joints[manager.process_name(robot.gripper_name)] = action[f'{side}_ee_joint_state']
        return joints, rejections

    def step_native(self, command: NativeCommand) -> StepReceipt:
        from XPolicyLab.policy.HWM0.hwm.runtime.robodojo.control import native_action
        from XPolicyLab.utils.action_chunks import validate_action_batch

        self._active()
        if len(command.values) != 16 or any(not 0 <= command.values[index] <= 1 for index in (7, 15)):
            raise RequestRejected('Expected two native link6 poses and normalized openings')
        action = native_action(np.asarray(command.values))
        schema = SimpleNamespace(action_type='ee', robot_action_dim_info=self.env.robot_action_dim_info)
        validate_action_batch([[action]], 1, schema)
        self._observation()
        applied, rejections = action, {}
        if self._hwm_guard is not None:
            action = self._hwm_guard.correct_command(self.slot, self.episode_id, self.steps, action)
            self.env.validate_action_dict(action)
            applied, rejections = self._guarded_joint_action(action)
        self.env.take_action_batch([applied], env_idx_list=[self.slot])
        self.gripper_commands = {arm: action[f'{arm}_ee_joint_state'][0] for arm in ('left', 'right')}
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={
            'controller': 'hwm0_pr286', 'ik_guard': self._hwm_guard is not None,
            'ik_rejections': rejections, 'control': action, 'sdk_command': applied,
        })

    def _actor_snapshot(self, state, raw):
        step = self.steps
        state.metadata['hwm0_native'] = [float(value) for side in ('left', 'right')
            for key in ('ee_pose', 'ee_joint_state') for value in raw['state'][f'{side}_{key}']] + [step]
        sample = self.memory.sample(step)
        frames = tuple(CapturedHistoryFrame(f'{self.episode_id}:head:{step + offset}', time.time(),
            (step + offset) / 25, step + offset, CameraFrame(image)) for offset, image in
            zip(sample['memory_frame_offsets'], sample['memory_images'], strict=True))
        return {'head': frames} if frames else {}


def run_official_episode(env, output: Path, run_agent: Callable[[str, Path], None], *, hybrid=False) -> None:
    """Run an external Agent against a fresh loopback endpoint on the SDK thread."""
    episode_id = uuid4().hex
    output = output / episode_id
    output.mkdir(parents=True, exist_ok=False)
    adapter = (OfficialHybridAdapter if hybrid else OfficialEpisodeAdapter)(env, output, episode_id)
    service = server = None
    try:
        state = adapter.start()
        owner = NativeOwner(adapter)
        info = EpisodeInfo(episode_id=episode_id, task=env.task_name, integration="robodojo",
                           environment=adapter.description,
                           capabilities=["motion", "capture", "joint_prefix", "preview"],
                           metadata={"task_id": env.task_name, "instruction": state.metadata["instruction"],
                                     "task_requirements": adapter.task_requirements,
                                     "seed": env.eval_seed, "layout_id": int(env.current_env_seed_map[0]),
                                     "layout_sha256": adapter.layout_sha256, "official_run_id": env.run_id,
                                     "skill_namespace": "robodojo"})
        service = EnvironmentService(owner, info, ArtifactStore(output / "environment"))
        service.initialize()
        server = HttpServer(create_app(build_router(service)))
        url = server.start_background()
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(run_agent, url, output / "agent")
            while not result.done():
                owner.pump()
            result.result()
    finally:
        try:
            if server is not None:
                server.request_stop()
                with ThreadPoolExecutor(max_workers=1) as pool:
                    stopped = pool.submit(server.stop, timeout_s=60)
                    while not stopped.done():
                        owner.pump()
                    stopped.result()
        finally:
            if service is None:
                adapter.close()
            else:
                service.close()
