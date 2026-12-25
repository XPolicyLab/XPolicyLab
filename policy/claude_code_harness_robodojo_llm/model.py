"""The policy server's side: it checks the settings and names the case, and serves no actions.

Claude Code works through tools and decides itself when it observes and acts, so it runs next to
the robot in the evaluation client. See deploy.py.
"""

from XPolicyLab.model_template import ModelTemplate

from .environment import load_robot, load_step_limit
from .settings import Settings


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        if model_cfg.get("eval_batch"):
            raise ValueError("claude_code_harness_robodojo_llm drives one environment; keep eval_batch: false")
        # A bad setting, or a robot or task that is not known, fails before the simulator starts.
        Settings.from_deployment(model_cfg)
        load_robot(model_cfg)
        load_step_limit(model_cfg)
        self.model_cfg = dict(model_cfg)

    def get_case(self):
        """The arguments of eval.sh that deploy.py needs."""
        names = ("bench_name", "task_name", "ckpt_name", "env_cfg_type", "seed")
        return {name: self.model_cfg.get(name) for name in names}

    def reset(self):
        """Nothing to clear: each episode has its own Claude Code process."""

    def update_obs(self, obs):
        raise NotImplementedError("claude_code_harness_robodojo_llm observes in the evaluation client, see deploy.py")

    def update_obs_batch(self, obs_list):
        raise NotImplementedError("claude_code_harness_robodojo_llm observes in the evaluation client, see deploy.py")

    def get_action(self):
        raise NotImplementedError("claude_code_harness_robodojo_llm acts in the evaluation client, see deploy.py")

    def get_action_batch(self, env_idx_list=None):
        raise NotImplementedError("claude_code_harness_robodojo_llm acts in the evaluation client, see deploy.py")
