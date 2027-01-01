"""XPolicyLab adapter for the public worldterminal-sdk client."""
from typing import Any
from XPolicyLab.model_template import ModelTemplate
from worldterminal_sdk import Client, ConnectionLost, arx_x5


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]):
        super().__init__()
        cfg = dict(model_cfg or {})
        self.robotwin = str(cfg.get("bench_name", "")).casefold() == "robotwin"
        self._profile = None
        if cfg.get("embodiment"):
            self._profile = arx_x5()
            if cfg["embodiment"] != self._profile["id"]:
                raise ValueError(f"Unknown embodiment: {cfg['embodiment']}")
        self._api_url = cfg.get("api_url")
        self._timeout = float(cfg.get("api_request_timeout_s") or 120)
        self._connect_timeout = float(cfg.get("api_connect_seconds") or 30)
        self.client = self._connect()

    def _connect(self) -> Client:
        return Client(
            self._api_url,
            embodiment=self._profile,
            timeout=self._timeout,
            connect_timeout=self._connect_timeout,
        )

    def reset(self):
        try:
            return self.client.reset()
        except ConnectionLost:
            try:
                self.client.close()
            except Exception:
                pass
            self.client = self._connect()
            return self.client.reset()

    def update_obs(self, obs):
        return self.client.update_observation(obs)

    def get_action(self):
        if self.robotwin:
            batch = self.client.poll()
            while batch.waiting:
                batch = self.client.poll()
            return list(batch.actions)
        return self.client.get_action()

    def on_trial_end(self, result=None):
        return self.client.end(result)

    def close(self):
        self.client.close()

    def update_obs_batch(self, obs_list):
        raise NotImplementedError('one WorldTerminal client per environment; eval_batch=false')

    def get_action_batch(self, env_idx_list=None):
        raise NotImplementedError('one WorldTerminal client per environment; eval_batch=false')
