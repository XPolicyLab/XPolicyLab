"""MR0 uses a dense custom RPC and must validate the full reply before stepping."""
import unittest

import numpy as np

from XPolicyLab.policy.Meituan_Robotics_0 import deploy
from XPolicyLab.utils.process_data import encode_image_bit


class Environment:
    action_type = 'joint'
    robot_action_dim_info = {'arm_dim': [1], 'ee_dim': [1]}

    def __init__(self, encoded=False):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        self.image = encode_image_bit(image) if encoded else image
        self.frames = {2: 0, 7: 0}
        self.ends = {2: 3, 7: 33}

    def get_obs(self, index=7):
        return dict(env_idx=index, state={}, instruction='stack bowls',
                    vision={c: {'color': self.image} for c in deploy.CAMERAS})

    def get_obs_batch(self, indices):
        return [self.get_obs(i) for i in indices]

    def get_running_env_idx_list(self):
        return [i for i in self.frames if self.frames[i] < self.ends[i]]

    def is_episode_end(self):
        return not self.get_running_env_idx_list()

    def take_action(self, action):
        self.frames[7] += 1

    def take_action_batch(self, actions, indices):
        assert len(actions) == len(indices)
        for i in indices:
            self.frames[i] += 1


class HistoryClient:
    def __init__(self, bad=False):
        self.requests = []
        self.bad = bad

    def call(self, func_name, obs=None):
        if func_name == 'reset':
            return
        assert func_name == 'predict_lam'
        if isinstance(obs, list):
            return [self.response(item) for item in obs]
        return self.response(obs)

    def response(self, obs):
        request = obs['lam_request']
        state, frame = request['state'], request['frame_index']
        self.requests.append((obs['env_idx'], frame))
        ends = range(max(4, state['through_frame'] + 1), frame + 1)
        state = deploy.advance_state(state, frame, np.zeros((len(ends), 32), dtype=np.float32))
        actions = [dict(arm_joint_state=[1.0], ee_joint_state=[0.0]) for _ in range(deploy.HORIZON)]
        if self.bad and obs['env_idx'] == 7:
            actions[-1]['arm_joint_state'] = [np.nan]
        return dict(schema=deploy.SCHEMA, episode_id=request['episode_id'], env_idx=obs['env_idx'],
                    frame_index=frame, state=state, actions=actions)


class HistoryDeploymentTests(unittest.TestCase):
    def test_partial_batch_completion_and_dense_history(self):
        for encoded in (False, True):
            with self.subTest(encoded=encoded):
                env, client = Environment(encoded), HistoryClient()
                deploy.eval_one_episode_batch(env, client)
                self.assertEqual(env.frames, env.ends)
                self.assertEqual(client.requests, [(2, 0), (7, 0), (7, 16), (7, 32)])

    def test_invalid_last_action_rejected_before_first_step(self):
        for single in (True, False):
            with self.subTest(single=single):
                env = Environment()
                loop = deploy.eval_one_episode if single else deploy.eval_one_episode_batch
                with self.assertRaises(ValueError):
                    loop(env, HistoryClient(bad=True))
                self.assertEqual(env.frames, {2: 0, 7: 0})
