"""Run the official evaluation loop with the policy's absolute EEF action schema."""

from XPolicyLab.policy.demo_policy import deploy as official


def eval_one_episode(TASK_ENV, model_client):
    if not getattr(TASK_ENV, "action_type", None):
        TASK_ENV.action_type = "ee"
    return official.eval_one_episode(TASK_ENV, model_client)


def eval_one_episode_batch(TASK_ENV, model_client):
    if not getattr(TASK_ENV, "action_type", None):
        TASK_ENV.action_type = "ee"
    return official.eval_one_episode_batch(TASK_ENV, model_client)
