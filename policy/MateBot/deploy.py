"""Official environment bridge: observations/actions only; scoring stays in the client."""

from time import monotonic

from XPolicyLab.utils.action_chunks import validate_action_chunk


def eval_one_episode(TASK_ENV, model_client):
    capabilities = model_client.call(func_name="reset")
    native = capabilities == {"native_chunks": True}
    executed = 0
    try:
        while not TASK_ENV.is_episode_end():
            model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
            if native:
                actions = model_client.call(func_name="get_action", obs=capabilities)
            else:
                actions = model_client.call(func_name="get_action")
            validate_action_chunk(actions, TASK_ENV)
            first = executed + 1
            started = monotonic()
            for index, action in enumerate(actions):
                if native and index:
                    # Preserve the per-control loop guard as well as the camera capture.
                    if TASK_ENV.is_episode_end():
                        break
                    TASK_ENV.get_obs()
                TASK_ENV.take_action(action)
                executed += 1
                if TASK_ENV.is_episode_end():
                    break
            if native:
                print(
                    f"[MateBot native chunk] start={first} submitted={len(actions)} "
                    f"executed={executed - first + 1} wall_s={monotonic() - started:.3f}",
                    flush=True,
                )
    except BaseException:
        # Cleanup must not hide the original evaluator/transport error.
        try:
            model_client.call(func_name="trial_end", obs={})
        except Exception:
            pass
        raise
    else:
        # Standard lifecycle notification, with no score/success payload.
        model_client.call(func_name="trial_end", obs={"executed_controls": executed} if native else {})


def eval_one_episode_batch(TASK_ENV, model_client):
    if int(TASK_ENV.num_envs) != 1:
        raise ValueError("MateBot supports one environment per policy server")
    eval_one_episode(TASK_ENV, model_client)
