"""Use the same per-action observation cadence as RoboTwin's serial client."""


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name='reset')
    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        model_client.call(func_name='update_obs', obs=obs)
        actions = model_client.call(func_name='get_action')
        if len(actions) != 8:
            raise ValueError('Expected exactly eight native actions')
        for index, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end() or index + 1 == len(actions):
                break
            model_client.call(func_name='update_obs', obs=TASK_ENV.get_obs())


def eval_one_episode_batch(TASK_ENV, model_client):
    raise ValueError('MevoY-WAM-1-Preview supports one environment per policy instance')
