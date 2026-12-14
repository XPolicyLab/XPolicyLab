"""Client-owned episode memory; every request is self-contained for shared servers."""
from collections import deque
from copy import deepcopy
import numpy as np
from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state

class EpisodeHistory:
    def __init__(self, obs):
        self.dims = get_robot_action_dim_info('arx_x5')
        # Keep the original transport representation; the server's shared decoder
        # decodes this additional camera just like the current three cameras.
        self.initial_head = deepcopy(obs['vision']['cam_head'])
        self.states = deque(maxlen=251)
        self.step = -1
        self.append(obs)

    def append(self, obs):
        state = pack_robot_state(obs, 'joint', self.dims, source_type='obs').astype(np.float32)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError('Invalid observed state')
        self.states.append(state.copy())
        self.step += 1

    def attach(self, obs):
        n = len(self.states)
        states = np.stack(self.states)
        states = np.concatenate([np.repeat(states[:1], 251-n, axis=0), states])
        return dict(obs, vision=dict(obs['vision'], cam_initial_head=deepcopy(self.initial_head)),
                    history_state=states, history_mask=np.arange(251)>=251-n,
                    control_step=self.step)

def validate_history(obs):
    states = np.asarray(obs['history_state'], dtype=np.float32)
    mask = np.asarray(obs['history_mask'])
    step = obs['control_step']
    if not isinstance(step, (int, np.integer)) or step < 0:
        raise ValueError('Invalid control step')
    if states.shape != (251,14) or not np.isfinite(states).all():
        raise ValueError('Invalid history state')
    expected = np.arange(251) >= 251-min(step+1,251)
    if mask.dtype != np.bool_ or mask.shape != (251,) or not np.array_equal(mask,expected):
        raise ValueError('Invalid history validity mask')
    n = int(mask.sum())
    if n < 251 and not np.array_equal(states[:251-n],np.repeat(states[251-n:252-n],251-n,axis=0)):
        raise ValueError('History padding must repeat first state')
    return states,mask
