from XPolicyLab.model_template import ModelTemplate

from .robo.server import RoboService


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        assert model_cfg["action_type"] == "joint", "this policy sends joint actions"
        self.model_cfg = model_cfg
        self.robo = RoboService(model_cfg)
        print(f"[Model] {model_cfg['policy_name']} ready, task={model_cfg.get('task_name')}, robo at {self.robo.url}")

    def reset(self):
        self.robo.reset()

    def begin_episode(self, info):
        return self.robo.begin_episode(info)

    def update_obs(self, obs):
        self.robo.on_obs(obs)

    def get_action(self):
        return self.robo.next_actions()

    def update_obs_batch(self, obs_list):
        if len(obs_list) != 1:
            raise ValueError("one environment per policy server (eval_batch: false)")
        self.update_obs(obs_list[0])

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is not None and list(env_idx_list) != [0]:
            raise ValueError("only environment index 0 is supported")
        return [self.get_action()]

    def end_episode(self, result):
        self.robo.end_episode(result)
        return {"ok": True}
