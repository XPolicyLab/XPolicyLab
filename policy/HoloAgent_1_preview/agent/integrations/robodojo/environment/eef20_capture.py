"""Transport native EEF20 state and upstream sampled memory with its snapshot."""
from contextlib import contextmanager
from pathlib import Path
import sys
import time
import numpy as np

from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.snapshots import CameraFrame, CapturedHistoryFrame
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.actor.backends.hwm.eef20_memory import SOURCE_FPS, memory_contract


@contextmanager
def capture_environment(native, source):
    root = str(Path(source).resolve(strict=True))
    sys.path.insert(0, root)
    try:
        from examples.simBenchmarks.RoboDojo.eval_horizon.common.visual_memory_capture import capture_visual_memory
        from starVLA.utils.visual_memory import VisualMemoryConfig

        manager = native.robot_manager
        arms = [robot for robot in manager.robot_list if robot.type == 'target']
        if len(arms) != 2 or any(robot.robot_name != 'x5' or robot.ee_link_name != 'link6'
                or tuple(manager.ik_solver[robot.robot_name].tool_frames) != ('link6',)
                or not np.allclose(manager.ik_solver[robot.robot_name].frame_bias, 0) for robot in arms):
            raise ValueError('EEF20 requires two native X5 link6 end effectors')
        config = VisualMemoryConfig.from_mapping(memory_contract())
        if native.obs_manager.collect_freq != config.source_fps:
            raise ValueError('EEF20 capture requires the 25 Hz RoboDojo control clock')
        sensors = native.obs_manager
        previous = (sensors.collect_extrinsic_matrix, sensors.robot_cfg['world_ee_state'],
                    sensors.robot_cfg['joint_states'])
        try:
            sensors.collect_extrinsic_matrix = True
            sensors.robot_cfg['world_ee_state'] = sensors.robot_cfg['joint_states'] = True
            with capture_visual_memory(native, config):
                yield
        finally:
            (sensors.collect_extrinsic_matrix, sensors.robot_cfg['world_ee_state'],
             sensors.robot_cfg['joint_states']) = previous
    finally:
        sys.path.remove(root)


def snapshot(adapter, raw):
    from examples.simBenchmarks.RoboDojo.eval_horizon.common.eef20_control import ENV_ORIGIN, encode_observation
    from XPolicyLab.policy.starVLA.robodojo_client_contract import build_world_to_camera_by_role

    origin = adapter.env.robot_manager.scene.env_origins[adapter.slot].detach().cpu().tolist()
    world_to_camera = build_world_to_camera_by_role(raw)['head']
    physical, inverse = encode_observation({**raw, ENV_ORIGIN: origin}, world_to_camera)
    step = raw['memory_control_step']
    if step != adapter.steps:
        raise ValueError('Memory capture and environment clocks disagree')
    frames = tuple(CapturedHistoryFrame(f'{adapter.episode_id}:head:{step + offset}', time.time(),
                   (step + offset) / SOURCE_FPS, step + offset, CameraFrame(image))
                   for offset, image in zip(raw['memory_frame_offsets'], raw['memory_images'], strict=True))
    return [*physical[0].tolist(), *inverse.flatten().tolist(), step], {'head': frames} if frames else {}
