"""XPolicy adapter with a bundled PhysBrain inference implementation."""
from pathlib import Path
import threading
import numpy as np
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state, unpack_robot_state
from .physbrain_vla.predictor import Predictor
from .history import validate_history

class Model(ModelTemplate):
    def __init__(self, model_cfg):
        self.cfg = dict(model_cfg)
        assert self.cfg['action_type'] == 'joint' and self.cfg['env_cfg_type'] == 'arx_x5'
        self.dims = get_robot_action_dim_info(self.cfg['env_cfg_type'])
        model_dir = resolve_checkpoint_root(self.cfg, Path(__file__).parent / 'checkpoints')
        self.predictor = Predictor(model_dir)
        assert sum(self.dims['arm_dim']) + sum(self.dims['ee_dim']) == self.predictor.contract['action_dim']
        self.lock = threading.Lock()
        self.reset()

    def infer_atomic(self, obs):
        history, valid = validate_history(obs)
        current = pack_robot_state(obs, 'joint', self.dims, source_type='obs').astype(np.float32)
        if not np.allclose(history[-1], current, rtol=0, atol=1e-6):
            raise ValueError('history must include the current observed state')
        images = [np.asarray(obs['vision'][key]['color']) for key in
                  ['cam_initial_head', 'cam_head', 'cam_left_wrist', 'cam_right_wrist']]
        for image in images:
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError('Expected RGB uint8 observations from the policy server')
        instruction = obs.get('instruction') or obs.get('instructions')
        if not isinstance(instruction, str) or not instruction:
            raise ValueError('missing instruction')
        with self.lock:
            actions = self.predictor.predict(images, instruction, history, valid,
                                              obs['client_id'], obs['episode_id'])
        if not np.isfinite(actions).all():
            raise ValueError('nonfinite action')
        return [unpack_robot_state(action, 'joint', self.dims, source_type='obs') for action in actions]

    def reset(self):
        self._observations = {}
        self._observation = None
        self.predictor.reset()

    def update_obs(self, obs):
        self._observation = obs

    def get_action(self):
        return self.infer_atomic(self._observation)

    def update_obs_batch(self, obs_list):
        self._observations = {int(obs['env_idx']): obs for obs in obs_list}

    def get_action_batch(self, env_idx_list=None):
        ids = list(self._observations) if env_idx_list is None else env_idx_list
        return [self.infer_atomic(self._observations[int(i)]) for i in ids]
