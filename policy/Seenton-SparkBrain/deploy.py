try:
    from XPolicyLab.utils.action_chunks import validate_action_batch, validate_action_chunk
except ModuleNotFoundError as error:
    if error.name != "XPolicyLab.utils.action_chunks":
        raise
    # Older RoboDojo checkouts lack the shared validators. This policy only
    # emits ARX X5 joint dictionaries, never packed vectors.
    from .harness import contracts

    def validate_action_chunk(actions, env):
        if not isinstance(actions, (list, tuple)) or not actions:
            raise ValueError("Expected a non-empty action chunk")
        dims = contracts.action_dimensions("arx_x5")
        for action in actions:
            contracts.action(action, dims)

    def validate_action_batch(chunks, count, env):
        if not isinstance(chunks, (list, tuple)) or len(chunks) != count or not chunks:
            raise ValueError("Expected one action chunk per active environment")
        for chunk in chunks:
            validate_action_chunk(chunk, env)
        if any(len(chunk) != len(chunks[0]) for chunk in chunks):
            raise ValueError("Batched action chunks must have the same length")
        return len(chunks[0])


def eval_one_episode(TASK_ENV, model_client):

    model_client.call(func_name="reset") # reset policy

    while not TASK_ENV.is_episode_end(): # Check whether the episode ends
        obs = TASK_ENV.get_obs() # Get Observation
        model_client.call(func_name="update_obs", obs=obs)  # Update Observation
        actions = model_client.call(func_name="get_action") # Get Action according to observation chunk
        validate_action_chunk(actions, TASK_ENV)

        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)

            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break

            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)

def eval_one_episode_batch(TASK_ENV, model_client):

    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end(): # Check whether the episode ends
        env_idx_list = TASK_ENV.get_running_env_idx_list() # Get Running Environment Index List
        if len(env_idx_list) == 0:
            break
        obs_list = TASK_ENV.get_obs_batch(env_idx_list) # Get Observation
        model_client.call(func_name="update_obs_batch", obs=obs_list)
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)  # Get Action according to observation chunk

        chunk_size = validate_action_batch(actions, len(env_idx_list), TASK_ENV)
        for action_idx in range(chunk_size): # Iterate over the action chunk
            current_action_list = [env_actions[action_idx] for env_actions in actions] # Get the current action list
            TASK_ENV.take_action_batch(current_action_list, env_idx_list) # Take the action

            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size: # Check whether the episode ends
                break

            running = set(TASK_ENV.get_running_env_idx_list()) # Get the running environment index list
            active_batch_idx = [i for i, env_idx in enumerate(env_idx_list) if env_idx in running] # Get the active batch index

            actions = [actions[i] for i in active_batch_idx] # Get the active action list
            env_idx_list = [env_idx_list[i] for i in active_batch_idx] # Get the active environment index list
            if not env_idx_list:
                break
            model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list)) # Update the observation
