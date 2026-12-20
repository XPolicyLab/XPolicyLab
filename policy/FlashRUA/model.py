"""Policy-server model stub for FlashRUA.

FlashRUA executes its closed-loop agent inside the evaluation client (`deploy.py`), matching
already-merged XPolicyLab agent entries such as `Mibot_RUA`. The policy server satisfies the
WebSocket `reset()` contract and rejects action requests.
"""

from __future__ import annotations

from XPolicyLab.model_template import ModelTemplate


class Model(ModelTemplate):
    def __init__(self, model_cfg=None):
        super().__init__()
        self.model_cfg = model_cfg

    def reset(self):
        return None

    def update_obs(self, obs):
        del obs

    def update_obs_batch(self, obs_list):
        del obs_list

    def get_action(self):
        raise RuntimeError("FlashRUA serves no actions: the agent runs in the evaluation client (deploy.py)")

    def get_action_batch(self, env_idx_list=None):
        del env_idx_list
        raise RuntimeError("FlashRUA serves no batched actions; run with eval_batch: false")
