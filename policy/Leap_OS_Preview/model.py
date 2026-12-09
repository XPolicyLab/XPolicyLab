"""XPolicyLab policy that forwards RoboDojo's eval observations to the rdskills server (tools/server.py) and returns its joint targets.

Copied to <RoboDojo overlay>/XPolicyLab/policy/Leap_OS_Preview. It runs in XPolicyLab's small venv (no torch); the skills run in another process.
The same forwarder, server and inference procedure for every task: nothing here or in the server looks at the task name.
"""

from multiprocessing.connection import Client

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.policy.Leap_OS_Preview.wire import pack, unpack


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        env_cfg_type = model_cfg.get("env_cfg_type")
        if env_cfg_type != "arx_x5":
            raise ValueError(f"Unsupported env_cfg_type {env_cfg_type!r}; Leap_OS_Preview only supports 'arx_x5'.")
        action_type = model_cfg.get("action_type")
        if action_type != "joint":
            raise ValueError(f"Unsupported action_type {action_type!r}; Leap_OS_Preview only supports 'joint'.")
        seed = model_cfg.get("seed")
        if seed is not None:
            if isinstance(seed, bool):
                raise ValueError(f"Invalid seed {seed!r}; expected an integer.")
            seed = int(seed)
        self.conn = Client(("127.0.0.1", int(model_cfg["rd_port"])), authkey=b"rdskills")
        try:
            self._call("config", {
                "env_cfg_type": env_cfg_type,
                "action_type": action_type,
                "seed": seed,
            })
        except Exception:
            self.conn.close()
            raise

    def _call(self, *msg):
        self.conn.send(pack(list(msg)))
        resp = unpack(self.conn.recv())
        if isinstance(resp, dict) and "__error__" in resp:
            raise ValueError(resp["__error__"])
        return resp

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        self._call("update", obs_list)

    def get_action(self):
        return self.get_action_batch()[0]

    def get_action_batch(self, env_idx_list=None):
        return self._call("act", env_idx_list)

    def reset(self):
        self._call("reset")
