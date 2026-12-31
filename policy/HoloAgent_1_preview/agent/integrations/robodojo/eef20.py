"""RoboDojo EEF20 observation and control binding (native link6, wxyz)."""

import numpy as np
from PIL import Image

from XPolicyLab.policy.HoloAgent_1_preview.agent.services.actor.contracts import ActorField, ActorProfile, HistoryFrame, HistoryRequirement
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.actor.images import encode_image
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.contracts import NativeCommand
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.actor.backends.hwm.eef20_memory import HISTORY_FRAMES, SOURCE_FPS
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.hybrid.adapters.arm_gripper import ArmActionLayout, ArmGripperBinding

from .actor_profiles import X5_CAMERAS
from .environment.kinematics import grasp_pose


def profile() -> ActorProfile:
    state, actions = [], []
    for arm in ('left', 'right'):
        for component in ('x', 'y', 'z', *(f'axis{i}' for i in range(6)), 'opening'):
            state.append(ActorField(name=f'{arm}_{component}', semantics='camera_absolute_eef20',
                                    frame='head_optical', unit='m' if component in ('x','y','z') else 'unitless'))
        for component in ('x', 'y', 'z', 'qw', 'qx', 'qy', 'qz', 'opening'):
            actions.append(ActorField(name=f'{arm}_{component}', semantics='native_absolute_pose',
                                      frame='environment', control_point='link6',
                                      unit='m' if component in ('x','y','z') else 'unitless'))
    state.extend(ActorField(name=f'env_from_camera_{i}', semantics='homogeneous_transform', unit='matrix')
                 for i in range(16))
    state.append(ActorField(name='control_step', semantics='simulation_clock', unit='step', minimum=0))
    return ActorProfile(name='robodojo_x5_eef20', cameras=list(X5_CAMERAS), observation_fields=state,
                        action_fields=actions, action_horizon=40, control_frequency_hz=SOURCE_FPS,
                        history={'head': HistoryRequirement(min_frames=0, max_frames=HISTORY_FRAMES, scope='recent')},
                        image_convention='Native RGB; head memory uses checkpoint preprocessing')


def official_profile() -> ActorProfile:
    base = profile()
    return base.model_copy(update=dict(name='robodojo_hwm0_native', action_horizon=40,
        observation_fields=[*base.action_fields, base.observation_fields[-1]]))


class Eef20Binding(ArmGripperBinding):
    def __init__(self, description, info, *, official=False):
        capture_key = 'hwm0_native' if official else 'eef20'
        self.official = official
        if official and not description.environment.metadata.get('hwm0_pr286_controls'):
            raise ValueError('Official HWM0 requires the PR #286 control adapter')
        if (info.profile != (official_profile() if official else profile()) or description.integration != 'robodojo'
                or not description.environment.metadata.get(f'{capture_key}_capture')
                or any(arm.control_frame != 'x5_grasp_site' for arm in description.environment.arms)):
            raise ValueError('EEF20 requires the calibrated dual-X5 capture and actor profile')
        layout = {arm: ArmActionLayout(position=tuple(f'{arm}_{key}' for key in ('x','y','z')),
                  quaternion=tuple(f'{arm}_{key}' for key in ('qw','qx','qy','qz')), gripper=f'{arm}_opening')
                  for arm in ('left','right')}
        super().__init__(name=info.profile.name, description=description, actor_info=info, action_layout=layout,
                         action_kind='cartesian_absolute', observation_encoder=lambda state: state['metadata'][capture_key],
                         default_actions=info.profile.action_horizon if official else 30, default_max_chunks=1)

    def encode_observation(self, inputs, instruction):
        observation = super().encode_observation(inputs, instruction)
        frames = []
        for sample in inputs.history.get('head', []):
            with Image.open(sample.path) as image:
                frames.append(HistoryFrame(**{key: getattr(sample, key) for key in
                    ('frame_id','captured_at','simulation_time_s','state_version')}, image=encode_image(np.asarray(image))))
        observation.history = {'head': frames}
        return observation

    def decode_prediction(self, prediction, manifest, images, scope):
        rows = []
        for row in prediction.actions:
            if len(row) != 16:
                raise ValueError('Expected two native link6 targets')
            converted = []
            for start in (0, 8):
                pose = grasp_pose(row[start:start + 7])
                converted.extend([*pose['position'], *pose['quaternion_wxyz'], row[start + 7]])
            rows.append(converted)
        proposal = super().decode_prediction(prediction.model_copy(update={'actions': rows}), manifest, images, scope)
        proposal.raw_actions = np.asarray(prediction.actions, dtype=float)
        return proposal

    def plan(self, proposal, decision, scope):
        if (self.official and decision['mode'] == 'student'
                and set(scope['active_groups']) == {'left', 'right'}):
            return [NativeCommand(values=row.tolist()) for row in proposal.raw_actions[:decision['steps']]]
        return super().plan(proposal, decision, scope)

    def compile_row(self, row, state):
        if isinstance(row, NativeCommand):
            return row
        return super().compile_row(row, state)
