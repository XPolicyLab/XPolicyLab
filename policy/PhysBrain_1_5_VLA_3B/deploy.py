"""Native RoboDojo batch stepping, with per-environment episode history."""
from uuid import uuid4
from .history import EpisodeHistory

def eval_one_episode_batch(TASK_ENV, model_client):
    model_client.call(func_name='reset')
    histories = {}
    episode = uuid4().hex
    replan = 0
    # Official debug environments have no task/layout metadata; metadata does not enter the model.
    task_name = str(getattr(TASK_ENV, "task_name", "debug"))
    eval_seed = int(getattr(TASK_ENV, "eval_seed", 0))
    layout_ids = getattr(TASK_ENV, "env_seeds", None)
    env_ids = TASK_ENV.get_running_env_idx_list()
    observations = TASK_ENV.get_obs_batch(env_ids)
    for i, obs in zip(env_ids, observations):
        histories[i] = EpisodeHistory(obs)
    while not TASK_ENV.is_episode_end():
        replan += 1
        requests = []
        for i, obs in zip(env_ids, observations):
            request = histories[i].attach(obs)
            request.update(client_id=f'native-env-{i}', episode_id=f'{episode}:{i}',
                           episode_serial=0, request_id=f'{episode}:{i}:{replan}',
                           replan=replan, task_name=task_name,
                           layout_id=int(layout_ids[i]) if layout_ids is not None else int(i),
                           eval_seed=eval_seed)
            requests.append(request)
        model_client.call(func_name='update_obs_batch', obs=requests)
        actions = model_client.call(func_name='get_action_batch', obs=env_ids)
        for action_index in range(len(actions[0])):
            TASK_ENV.take_action_batch([chunk[action_index] for chunk in actions], env_ids)
            if TASK_ENV.is_episode_end():
                return
            running = set(TASK_ENV.get_running_env_idx_list())
            keep = [k for k, i in enumerate(env_ids) if i in running]
            actions = [actions[k] for k in keep]
            env_ids = [env_ids[k] for k in keep]
            observations = TASK_ENV.get_obs_batch(env_ids)
            for i, obs in zip(env_ids, observations):
                histories[i].append(obs)

def eval_one_episode(TASK_ENV, model_client):
    return eval_one_episode_batch(TASK_ENV, model_client)
