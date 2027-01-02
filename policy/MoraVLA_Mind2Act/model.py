"""XPolicyLab entry point for the single-stream Mind2Act evaluator."""

from XPolicyLab.model_template import ModelTemplate

from .profiles import resolve


def check_robot(env_cfg_type):
    """Validate the shared X5 schema when running inside a full XPolicyLab workspace."""
    from XPolicyLab.utils.process_data import get_robot_action_dim_info, get_robot_state_schema

    try:
        info = get_robot_action_dim_info(env_cfg_type)
    except FileNotFoundError as exc:
        # A standalone Mind2Act server has no sibling RoboDojo env_cfg.
        # The official packet and X5 IK checks still run on every observation.
        if not exc.filename or not exc.filename.endswith("/arx_x5.yml"):
            raise
        return
    schema = get_robot_state_schema("joint", info)
    if tuple(schema.values()) != (6, 1, 6, 1):
        raise ValueError("The Mind2Act RPC contract requires two X5 arms with one gripper each")


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        cfg = resolve(model_cfg)
        from .checkpoint import build_policy

        check_robot(cfg["env_cfg_type"])
        self.adapter = build_policy(cfg)
        self.model = self.adapter.core

    def reset(self):
        return self.adapter.reset()

    def update_obs(self, obs):
        return self.adapter.update_obs(obs)

    def get_action(self):
        return self.adapter.get_action()

    def get_metadata(self):
        return self.adapter.get_metadata()

    def update_obs_batch(self, obs_list):
        raise ValueError("Use a separate Mind2Act server for each episode stream")

    def get_action_batch(self, env_idx_list=None):
        raise ValueError("Mind2Act executes one 50-step chunk per observation")
