import os
import socket
import uuid

try:
    from XPolicyLab.utils.action_chunks import validate_action_chunk
    from XPolicyLab.policy.demo_policy.deploy import eval_one_episode_batch as _eval_batch
except ModuleNotFoundError as exc:
    # The project's pinned simulator predates the upstream action validator.
    if exc.name != "XPolicyLab.utils.action_chunks":
        raise
    validate_action_chunk = None

# XXWAMMem keeps per-episode observation history on the policy server.  Every
# executed action records exactly one observation through update_obs, and each
# call carries this process's client id so one server can serve several
# simulator clients without mixing their histories.  A single-client official
# evaluation behaves exactly as without the id.
_CLIENT_ID_FIELD = "_xx_wam_mem_client_id"
_CLIENT_ID = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


def _with_client_id(obs):
    tagged = dict(obs)
    tagged[_CLIENT_ID_FIELD] = _CLIENT_ID
    return tagged


def _declare_action_space(env):
    # Older RoboDojo clients omit action_type from their runtime deploy_cfg.
    cfg = getattr(env, "deploy_cfg", None)
    if not getattr(env, "action_type", None) and not (cfg and cfg.get("action_type")):
        env.action_type = "ee"


def eval_one_episode_batch(TASK_ENV, model_client):
    _declare_action_space(TASK_ENV)
    if validate_action_chunk is None:
        raise NotImplementedError("Batch deployment requires the current XPolicyLab client.")
    return _eval_batch(TASK_ENV, model_client)


def eval_one_episode(TASK_ENV, model_client):
    _declare_action_space(TASK_ENV)
    model_client.call(func_name="reset")
    use_layout_cache = model_client.call(func_name="reset_client", obs={_CLIENT_ID_FIELD: _CLIENT_ID})

    while not TASK_ENV.is_episode_end():  # Check whether the episode ends
        obs = TASK_ENV.get_obs()  # Get Observation
        model_client.call(func_name="update_obs", obs=_with_client_id(obs))

        request = {_CLIENT_ID_FIELD: _CLIENT_ID}
        if use_layout_cache:
            request["rynnbrain_layout"] = dict(seed=int(TASK_ENV.eval_seed), task=TASK_ENV.task_name,
                                              layout_id=int(TASK_ENV.env_seeds[obs["env_idx"]]))
        actions = model_client.call(func_name="get_action", obs=request)
        if validate_action_chunk is not None:
            validate_action_chunk(actions, TASK_ENV)
        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)

            if TASK_ENV.is_episode_end():
                break
            if action_idx != len(actions) - 1:
                obs = TASK_ENV.get_obs()  # Get Observation
                model_client.call(func_name="update_obs", obs=_with_client_id(obs))
