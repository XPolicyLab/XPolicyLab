import traceback
import numpy as np

ACTION_KEYS = ("left_arm_joint_state", "right_arm_joint_state", "left_ee_joint_state", "right_ee_joint_state")


class Episode:
    def __init__(self, env, client):
        self.env = env
        self.client = client
        self.step_lim = int(getattr(env, "step_lim", None) or env.episode_step_limit)
        self.steps = 0

    def act(self, action):
        self.env.take_action(action)
        self.steps += 1

    def send_obs(self, obs):
        payload = dict(obs)
        payload["hpp_step"] = self.steps
        payload["hpp_step_lim"] = self.step_lim
        self.client.call(func_name="update_obs", obs=payload)


def eval_one_episode(TASK_ENV, model_client):
    ep = Episode(TASK_ENV, model_client)
    model_client.call(func_name="begin_episode",
                      obs={"task_name": getattr(TASK_ENV, "task_name", None), "step_lim": ep.step_lim})
    status = "crashed"
    try:
        run_episode(ep)
        status = "completed"
    finally:
        try:
            model_client.call(func_name="end_episode",
                              obs={"status": status, "steps": ep.steps, "step_lim": ep.step_lim})
        except Exception:
            traceback.print_exc()


def run_episode(ep):
    env, client = ep.env, ep.client
    obs = env.get_obs()
    ep.send_obs(obs)
    while not env.is_episode_end():
        reply = client.call(func_name="get_action")
        if isinstance(reply, dict):
            if reply.get("done"):
                hold_until_limit(ep, obs)
                env.is_episode_end()
                return
            elif not reply.get("wait"):
                raise ValueError(f"unexpected get_action reply with keys {sorted(reply)}")
            continue
        for action in reply:
            ep.act(action)
            ended = env.is_episode_end()
            obs = env.get_obs()
            if ended:
                break
            ep.send_obs(obs)


def hold_until_limit(ep, obs):
    state = obs["state"]
    hold = {key: np.asarray(state[key], np.float32).copy() for key in ACTION_KEYS}
    while ep.steps < ep.step_lim:
        ep.act(hold)
