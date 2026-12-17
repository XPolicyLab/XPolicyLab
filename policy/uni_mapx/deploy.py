"""Single-environment rollout. A pending planner reply consumes no simulator step."""

from contextlib import suppress

from XPolicyLab.utils.action_chunks import validate_action_chunk


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    try:
        while not TASK_ENV.is_episode_end():
            model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
            while True:
                reply = model_client.call(func_name="poll_action")
                if not isinstance(reply, dict) or type(reply.get("ready")) is not bool:
                    raise ValueError("Invalid Uni-MapX poll response")
                if reply["ready"]:
                    break
            actions = reply.get("actions")
            validate_action_chunk(actions, TASK_ENV)
            if len(actions) != 1:
                raise ValueError("Uni-MapX requires fresh observations between actions")
            TASK_ENV.take_action(actions[0])
    except BaseException:
        # Preserve the original failure if cleanup loses its connection as well.
        with suppress(Exception):
            model_client.call(func_name="trial_end", obs={})
        raise
    else:
        model_client.call(func_name="trial_end", obs={})


def eval_one_episode_batch(TASK_ENV, model_client):
    raise NotImplementedError("Uni-MapX requires eval_batch=false")
