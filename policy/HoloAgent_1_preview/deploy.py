"""RoboDojo single-room callback. The SDK owns reset and scoring."""

import os


def eval_one_episode(TASK_ENV, model_client):
    if os.environ.get('EVAL_ENV_TYPE') == 'debug':
        from XPolicyLab.policy.HWM0.deploy import eval_one_episode as run_model_loop

        return run_model_loop(TASK_ENV, model_client)

    from .agent.integrations.robodojo.environment.xpl_callback import eval_one_episode as run_agent

    return run_agent(TASK_ENV, model_client)


def eval_one_episode_batch(TASK_ENV, model_client):
    raise NotImplementedError('HoloAgent_1_preview requires eval_batch=false')
