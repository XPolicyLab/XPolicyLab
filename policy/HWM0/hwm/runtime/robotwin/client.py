"""XPolicyLab debug/SDK rollout hooks; simulation uses the official RoboTwin CLI."""


def _run(env, client, batch):
    from XPolicyLab.utils.action_chunks import validate_action_batch

    client.call(func_name="reset")
    while not env.is_episode_end():
        indices = list(env.get_running_env_idx_list()) if batch else [0]
        if not indices:
            break
        observations = env.get_obs_batch(indices) if batch else [env.get_obs()]
        client.call(func_name="update_obs_batch", obs=observations)
        chunks = client.call(func_name="get_action_batch", obs=indices)
        length = validate_action_batch(chunks, len(indices), env)
        for step in range(length):
            commands = [chunk[step] for chunk in chunks]
            if batch:
                env.take_action_batch(commands, indices)
            else:
                env.take_action(commands[0])
            if env.is_episode_end() or step + 1 == length:
                break
            if batch:
                running = set(env.get_running_env_idx_list())
                kept = [j for j, i in enumerate(indices) if i in running]
                indices, chunks = [indices[j] for j in kept], [chunks[j] for j in kept]
            if not indices:
                break
            observations = env.get_obs_batch(indices) if batch else [env.get_obs()]
            client.call(func_name="update_obs_batch", obs=observations)


def eval_one_episode(env, client):
    _run(env, client, False)


def eval_one_episode_batch(env, client):
    _run(env, client, True)
