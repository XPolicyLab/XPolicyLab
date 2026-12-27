"""Pass-through to the remote policy server of COAP: one remote evaluation per environment."""
import os
import signal
import threading
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from client_server.ws.model_client import WsModelClient
from XPolicyLab.model_template import ModelTemplate


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        if model_cfg["action_type"] != "joint":
            raise ValueError(f"COAP sends joint actions only, got action_type={model_cfg['action_type']!r}")
        self.url = os.environ.get("POLICY_ENDPOINT_URL") or model_cfg.get("endpoint_url")
        if not self.url:
            raise ValueError("COAP: set POLICY_ENDPOINT_URL to the address of the remote policy server")
        self.task, self.run = model_cfg["task_name"], uuid4().hex
        self.sessions, self.pool = {}, ThreadPoolExecutor(64)
        self._session(0)
        signal.signal(signal.SIGTERM, self._end)        # how eval.sh ends this server

    def _session(self, env_idx):
        """The connection of one environment, opened when it is first needed."""
        if env_idx not in self.sessions:
            name = f"{self.task}_{self.run}_{env_idx}"
            session = WsModelClient(url=self.url, evaluation_id=name, trial_id=name, action_case_id=f"{self.task}_case")
            session.call("reset")
            self.sessions[env_idx] = session
        return self.sessions[env_idx]

    def _each(self, func_name, env_idx_list, payloads):
        """The same call for several environments at the same time; the answers in the order of env_idx_list."""
        return list(self.pool.map(lambda i, x: self._session(i).call(func_name, x), env_idx_list, payloads))

    def update_obs(self, obs):
        self._session(0).call("update_obs", obs)

    def get_action(self):
        return self._session(0).call("get_action")

    def update_obs_batch(self, obs_list):
        self._each("update_obs", [obs["env_idx"] for obs in obs_list], obs_list)

    def get_action_batch(self, env_idx_list=None):
        env_idx_list = sorted(self.sessions) if env_idx_list is None else env_idx_list
        chunks = self._each("get_action", env_idx_list, [None] * len(env_idx_list))
        steps = min(map(len, chunks), default=0)        # the environments of a batch get equally many steps
        return [chunk[:steps] for chunk in chunks]

    def reset(self):
        self._each("reset", list(self.sessions), [None] * len(self.sessions))

    def _end(self, *_):
        """Close the remote evaluations, then exit at once, even when a call is still waiting for its answer."""
        signal.signal(signal.SIGTERM, signal.SIG_IGN)       # a second signal must not start this again
        closing = [threading.Thread(target=session.close, daemon=True) for session in list(self.sessions.values())]
        for thread in closing:
            thread.start()
        for thread in closing:
            thread.join(5)
        os._exit(0)
