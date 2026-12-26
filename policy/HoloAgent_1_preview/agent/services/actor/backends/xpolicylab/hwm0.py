"""Adapt the official stateless HWM0 context RPC to one borrowed SDK session."""

import hashlib

from XPolicyLab.policy.HoloAgent_1_preview.agent.services.actor.contracts import ActorInfo, NumericChunk, validate_observation
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.actor.images import decode_image
from .conditioning import EXTERNAL_SUBTASK, uses_external_subtask

REVISION = '05176a54c2b9118090f78fb466a1f22e18a12fb6'


class OfficialHwmActor:
    def __init__(self, client, profile, checkpoint_sha256: str, *, posttrain_subtask: str = 'internal'):
        self.client = client
        self.predictions = 0
        self.external_subtask = uses_external_subtask(checkpoint_sha256, posttrain_subtask)
        revision = f'{REVISION}+{EXTERNAL_SUBTASK}' if self.external_subtask else REVISION
        self.info = ActorInfo(model='HWM0', runtime='xpolicylab_hwm0', profile=profile,
            model_config_name=f'XPolicyLab#286@{revision}', checkpoint_sha256=checkpoint_sha256,
            model_id=hashlib.sha256(f'{revision}:{checkpoint_sha256}'.encode()).hexdigest())

    def create_session(self):
        return object()

    def close_session(self, state):
        pass

    def close(self):
        """The SDK owns its WS client."""

    def predict_batch(self, requests):
        from XPolicyLab.policy.HWM0.hwm.runtime.robodojo.control import control_chunk, ENV_FROM_HEAD_CAMERA

        work, = requests
        observation = work.observation
        validate_observation(observation, self.info.profile)
        step = int(observation.state[-1])
        history = observation.history['head']
        offsets = [frame.state_version - step for frame in history]
        if step != observation.state[-1] or offsets != list(range(-min(20, step // 25) * 25, 0, 25)):
            raise ValueError('HWM0 requires complete head memory on the 25 Hz control clock')
        state = {}
        for index, arm in enumerate(('left', 'right')):
            start = index * 8
            state[f'{arm}_ee_pose'] = observation.state[start:start + 7]
            state[f'{arm}_ee_joint_state'] = observation.state[start + 7:start + 8]
        if not (observation.task_instruction or '').strip():
            raise ValueError('HWM0 requires a nonempty episode goal')
        row = dict(state=state, env_idx=0, instruction=observation.task_instruction,
            vision={f'cam_{name}': {'color': decode_image(image)} for name, image in observation.images.items()},
            memory_images=[decode_image(frame.image) for frame in history], memory_frame_offsets=offsets,
            memory_time_offsets_seconds=[offset / 25 for offset in offsets])
        if self.external_subtask:
            if not observation.instruction.strip():
                raise ValueError('External conditioning requires a nonempty current subtask')
            row['current_subtask'] = observation.instruction
        raw, = self.client.call(func_name='infer_context', obs=[row])
        controls = control_chunk(raw, ENV_FROM_HEAD_CAMERA, self.info.profile.action_horizon)
        chunk = NumericChunk(actions=[[value for key in state for value in control[key]] for control in controls],
            evidence={'inference_method': 'infer_context', 'policy_revision': REVISION, 'control_step': step})
        self.predictions += 1
        if self.external_subtask:
            chunk.evidence['conditioning'] = EXTERNAL_SUBTASK
        return [chunk]
